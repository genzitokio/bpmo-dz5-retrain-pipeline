"""Send real HTTP traffic to the live Flask A/B router across 70/30 and 50/50 (user_id % 2) phases."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
import requests

from src.config import load_config, resolve_path


def run_traffic_simulation(base_url: str | None = None, reset_first: bool = True) -> dict[str, Any]:
    cfg = load_config()
    host = cfg["ab_test"]["router_host"]
    port = int(cfg["ab_test"]["router_port"])
    url = base_url or f"http://{host}:{port}"

    ab_df = pd.read_csv(resolve_path(cfg["paths"]["data_dir"]) / "ab_test.csv")
    target_col = cfg["project"]["target_col"]
    feature_cols = [c for c in ab_df.columns if c not in {target_col, "user_id"}]

    session = requests.Session()
    health = session.get(f"{url}/health", timeout=10).json()
    if reset_first:
        session.post(f"{url}/reset_logs", timeout=10).raise_for_status()

    # Phase 1: 70/30 sticky weighted canary split (first 1,000 unseen clients)
    phase1_df = ab_df.iloc[:1000].reset_index(drop=True)
    split1 = session.post(
        f"{url}/split",
        json={"traffic_b": 0.30, "routing_mode": "weighted"},
        timeout=10,
    ).json()

    t0 = time.perf_counter()
    sample_responses = []
    for i, row in phase1_df.iterrows():
        payload = {
            "user_id": int(row["user_id"]),
            "phase": "phase1_70_30_canary",
            "features": {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in feature_cols},
            "y_true": int(row[target_col]),
        }
        resp = session.post(f"{url}/predict", json=payload, timeout=15)
        resp.raise_for_status()
        if i < 3:
            sample_responses.append(resp.json())
    p1_elapsed = time.perf_counter() - t0

    # Phase 2: 50/50 deterministic split via user_id % 2 (next 1,000 unseen clients)
    phase2_df = ab_df.iloc[1000:2000].reset_index(drop=True)
    split2 = session.post(
        f"{url}/split",
        json={"traffic_b": 0.50, "routing_mode": "mod2"},
        timeout=10,
    ).json()

    t1 = time.perf_counter()
    for i, row in phase2_df.iterrows():
        payload = {
            "user_id": int(row["user_id"]),
            "phase": "phase2_50_50_mod2",
            "features": {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in feature_cols},
            "y_true": int(row[target_col]),
        }
        resp = session.post(f"{url}/predict", json=payload, timeout=15)
        resp.raise_for_status()
        if i < 2:
            sample_responses.append(resp.json())
    p2_elapsed = time.perf_counter() - t1

    metrics = session.get(f"{url}/metrics", timeout=10).json()
    proof = {
        "router_url": url,
        "initial_health": health,
        "phase1_config": split1,
        "phase1_requests": len(phase1_df),
        "phase1_elapsed_sec": round(p1_elapsed, 2),
        "phase2_config": split2,
        "phase2_requests": len(phase2_df),
        "phase2_elapsed_sec": round(p2_elapsed, 2),
        "sample_responses": sample_responses,
        "router_metrics": metrics,
    }
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "flask_smoke_proof.json").write_text(
        json.dumps(proof, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[TRAFFIC] Sent {len(phase1_df) + len(phase2_df)} requests in {p1_elapsed + p2_elapsed:.2f}s | "
        f"breakdown={metrics['breakdown']}"
    )
    return proof


if __name__ == "__main__":
    run_traffic_simulation()
