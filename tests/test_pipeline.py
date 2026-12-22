"""Automated tests covering drift detection, Flask A/B router, traffic splits, and stat analysis."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.app import choose_variant, create_app
from src.config import load_config
from src.drift import compute_psi, detect_drift


class _DummyModel:
    def __init__(self, prob_value: float) -> None:
        self.prob_value = prob_value

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        p1 = np.full(n, self.prob_value, dtype=float)
        return np.column_stack([1.0 - p1, p1])


def test_psi_clean_vs_drifted() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(loc=40.0, scale=10.0, size=2000)
    clean = rng.normal(loc=40.2, scale=10.0, size=1000)
    drifted = rng.normal(loc=55.0, scale=12.0, size=1000)

    assert compute_psi(ref, clean) < 0.05
    assert compute_psi(ref, drifted) > 0.20


def test_detect_drift_triggers_only_on_shift() -> None:
    cfg = load_config()
    rng = np.random.default_rng(123)
    n = 1000
    ref_df = pd.DataFrame(
        {
            "age": rng.normal(38, 9, n),
            "balance": rng.normal(1200, 500, n),
            "day": rng.integers(1, 29, n),
            "campaign": rng.integers(1, 5, n),
            "pdays": np.full(n, -1),
            "previous": np.zeros(n),
            "contact": rng.choice(["unknown", "cellular"], size=n, p=[0.7, 0.3]),
            "y": rng.choice([0, 1], size=n, p=[0.9, 0.1]),
        }
    )
    clean_df = ref_df.sample(n=500, random_state=1).reset_index(drop=True)
    drifted_df = ref_df.copy()
    drifted_df["age"] = drifted_df["age"] + 14.0
    drifted_df["contact"] = "cellular"

    clean_res = detect_drift(ref_df, clean_df, cfg=cfg, label="clean")
    drift_res = detect_drift(ref_df, drifted_df, cfg=cfg, label="drifted")

    assert clean_res["drift_detected"] is False
    assert clean_res["action"] == "skip_retraining"
    assert drift_res["drift_detected"] is True
    assert drift_res["action"] == "trigger_retraining"
    assert "age" in drift_res["drifted_features"]


def test_choose_variant_modes() -> None:
    # mod2 exact 50/50 parity
    assert choose_variant(100, 0.5, mode="mod2") == "A"
    assert choose_variant(101, 0.5, mode="mod2") == "B"

    # Sticky determinism
    first = choose_variant(123456, 0.3, mode="weighted")
    for _ in range(5):
        assert choose_variant(123456, 0.3, mode="weighted") == first

    # 70/30 distribution roughly matches over 2000 distinct users
    b_share = np.mean([choose_variant(u, 0.3, mode="weighted") == "B" for u in range(2000)])
    assert 0.25 <= b_share <= 0.35


def test_flask_ab_router_dynamic_split_and_logging(tmp_path: Path) -> None:
    cfg = load_config()
    sqlite_p = tmp_path / "ab.sqlite"
    csv_p = tmp_path / "ab.csv"
    models = {
        "A": {"model": _DummyModel(0.25), "model_name": "test_clf", "version": "1", "stage": "Production", "alias": "@production"},
        "B": {"model": _DummyModel(0.80), "model_name": "test_clf", "version": "2", "stage": "Staging", "alias": "@staging"},
    }
    app = create_app(cfg=cfg, models_override=models, sqlite_path_override=sqlite_p, csv_path_override=csv_p)
    client = app.test_client()

    # Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert h.get_json()["variants"]["A"]["version"] == "1"
    assert h.get_json()["variants"]["B"]["version"] == "2"

    # Dynamic switch to 50/50 mod2
    s = client.post("/split", json={"traffic_b": 0.5, "routing_mode": "mod2"})
    assert s.status_code == 200
    assert s.get_json()["routing_mode"] == "mod2"

    for uid in range(100, 110):
        resp = client.post(
            "/predict",
            json={"user_id": uid, "phase": "unit", "features": {"age": 40, "balance": 1000}, "y_true": uid % 2},
        )
        assert resp.status_code == 200
        data = resp.get_json()
        expected = "B" if uid % 2 == 1 else "A"
        assert data["variant"] == expected
        assert data["prediction"] == (1 if expected == "B" else 0)

    # Dynamic switch to 70/30
    s2 = client.post("/split", json={"traffic_b": 0.3, "routing_mode": "weighted"})
    assert s2.status_code == 200
    assert s2.get_json()["traffic_b"] == 0.3

    # Verify SQLite and CSV persistence
    with sqlite3.connect(sqlite_p) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM ab_requests").fetchone()[0]
    assert cnt == 10
    csv_df = pd.read_csv(csv_p)
    assert len(csv_df) == 10
    assert set(["request_id", "user_id", "model_version", "variant", "features_json", "prediction", "proba"]).issubset(
        csv_df.columns
    )
    sample_feats = json.loads(csv_df["features_json"].iloc[0])
    assert sample_feats["age"] == 40
