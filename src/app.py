"""Stage 4: Flask A/B router serving Production (A) and Staging (B) models from MLflow Registry.

Features:
- Loads @production and @staging models via MLflow Model Registry API.
- Dynamic traffic splitting via POST /split (supports sticky weighted 70/30, 50/50, and user_id % 2).
- Dual structured logging of every request to SQLite and CSV:
  request_id, timestamp, phase, user_id, model_name, model_version, stage, variant,
  traffic_b, routing_mode, features_json, prediction, proba, latency_ms, y_true.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request
from mlflow import MlflowClient

from src.config import load_config, resolve_path

CSV_COLUMNS = [
    "request_id",
    "timestamp",
    "phase",
    "user_id",
    "model_name",
    "model_version",
    "stage",
    "variant",
    "traffic_b",
    "routing_mode",
    "features_json",
    "prediction",
    "proba",
    "latency_ms",
    "y_true",
]


class RequestLogger:
    """Thread-safe SQLite + CSV logger for A/B routing requests."""

    def __init__(self, sqlite_path: Path, csv_path: Path) -> None:
        self.sqlite_path = sqlite_path
        self.csv_path = csv_path
        self._lock = threading.Lock()
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_storage()

    def _init_storage(self) -> None:
        with self._lock:
            with sqlite3.connect(self.sqlite_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ab_requests (
                        request_id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        phase TEXT NOT NULL,
                        user_id INTEGER NOT NULL,
                        model_name TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        variant TEXT NOT NULL,
                        traffic_b REAL NOT NULL,
                        routing_mode TEXT NOT NULL,
                        features_json TEXT NOT NULL,
                        prediction INTEGER NOT NULL,
                        proba REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        y_true INTEGER
                    )
                    """
                )
                conn.commit()

            if not self.csv_path.exists():
                with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                    writer.writeheader()

    def reset(self) -> None:
        """Clear previous request logs (used when starting a fresh evaluation experiment)."""
        with self._lock:
            with sqlite3.connect(self.sqlite_path) as conn:
                conn.execute("DELETE FROM ab_requests")
                conn.commit()
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        with self._lock:
            with sqlite3.connect(self.sqlite_path) as conn:
                conn.execute(
                    """
                    INSERT INTO ab_requests (
                        request_id, timestamp, phase, user_id, model_name, model_version,
                        stage, variant, traffic_b, routing_mode, features_json,
                        prediction, proba, latency_ms, y_true
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [row[c] for c in CSV_COLUMNS],
                )
                conn.commit()
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
                writer.writerow(row)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            with sqlite3.connect(self.sqlite_path) as conn:
                rows = conn.execute(
                    """
                    SELECT phase, variant, model_version, COUNT(*), AVG(latency_ms),
                           AVG(prediction), AVG(proba),
                           SUM(CASE WHEN y_true IS NOT NULL THEN 1 ELSE 0 END)
                    FROM ab_requests
                    GROUP BY phase, variant, model_version
                    ORDER BY phase, variant
                    """
                ).fetchall()
                total = conn.execute("SELECT COUNT(*) FROM ab_requests").fetchone()[0]
        return {
            "total_requests": int(total),
            "breakdown": [
                {
                    "phase": r[0],
                    "variant": r[1],
                    "model_version": r[2],
                    "count": int(r[3]),
                    "avg_latency_ms": round(float(r[4] or 0.0), 3),
                    "pred_positive_rate": round(float(r[5] or 0.0), 4),
                    "avg_proba": round(float(r[6] or 0.0), 4),
                    "labeled_count": int(r[7] or 0),
                }
                for r in rows
            ],
        }


def choose_variant(user_id: int, traffic_b: float, mode: str = "weighted") -> str:
    """Assign user to variant A (Production) or B (Staging)."""
    if mode == "mod2":
        return "B" if (abs(int(user_id)) % 2 == 1) else "A"
    if traffic_b <= 0.0:
        return "A"
    if traffic_b >= 1.0:
        return "B"
    # Deterministic sticky bucketing by SHA-256(user_id)
    digest = hashlib.sha256(str(int(user_id)).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / 2**32
    return "B" if bucket < traffic_b else "A"


def _load_models_from_mlflow(tracking_uri: str, model_name: str) -> dict[str, dict[str, Any]]:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    prod_mv = client.get_model_version_by_alias(model_name, "production")
    staging_mv = client.get_model_version_by_alias(model_name, "staging")

    model_a = mlflow.sklearn.load_model(f"models:/{model_name}@production")
    model_b = mlflow.sklearn.load_model(f"models:/{model_name}@staging")

    return {
        "A": {
            "model": model_a,
            "model_name": model_name,
            "version": str(prod_mv.version),
            "stage": "Production",
            "alias": "@production",
        },
        "B": {
            "model": model_b,
            "model_name": model_name,
            "version": str(staging_mv.version),
            "stage": "Staging",
            "alias": "@staging",
        },
    }


def create_app(
    cfg: dict[str, Any] | None = None,
    models_override: dict[str, dict[str, Any]] | None = None,
    sqlite_path_override: Path | None = None,
    csv_path_override: Path | None = None,
) -> Flask:
    cfg = cfg or load_config()
    app = Flask(__name__)

    model_name = cfg["automl"]["registered_model_name"]
    tracking_uri = cfg["mlflow_tracking_uri"]
    threshold = float(cfg["business"]["decision_threshold"])

    sqlite_path = sqlite_path_override or resolve_path(cfg["paths"]["ab_sqlite"])
    csv_path = csv_path_override or resolve_path(cfg["paths"]["ab_csv"])
    logger = RequestLogger(sqlite_path=sqlite_path, csv_path=csv_path)

    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "traffic_b": float(cfg["ab_test"]["default_traffic_b"]),
        "routing_mode": "weighted",
        "models": models_override if models_override is not None else _load_models_from_mlflow(tracking_uri, model_name),
        "threshold": threshold,
    }

    @app.get("/health")
    def health():
        with state_lock:
            models = state["models"]
            info = {
                "status": "ok",
                "model_name": model_name,
                "mlflow_tracking_uri": tracking_uri,
                "traffic_b": state["traffic_b"],
                "traffic_a": round(1.0 - state["traffic_b"], 4),
                "routing_mode": state["routing_mode"],
                "variants": {
                    k: {"version": v["version"], "stage": v["stage"], "alias": v["alias"]}
                    for k, v in models.items()
                },
                "logged_requests": logger.summary()["total_requests"],
            }
        return jsonify(info), 200

    @app.get("/split")
    def get_split():
        with state_lock:
            return (
                jsonify(
                    {
                        "traffic_b": state["traffic_b"],
                        "traffic_a": round(1.0 - state["traffic_b"], 4),
                        "routing_mode": state["routing_mode"],
                    }
                ),
                200,
            )

    @app.post("/split")
    def update_split():
        payload = request.get_json(force=True, silent=False) or {}
        if "traffic_b" not in payload:
            return jsonify({"error": "Missing required field: traffic_b"}), 400
        try:
            traffic_b = float(payload["traffic_b"])
        except (TypeError, ValueError):
            return jsonify({"error": "traffic_b must be numeric"}), 400
        if not (0.0 <= traffic_b <= 1.0):
            return jsonify({"error": "traffic_b must be in [0.0, 1.0]"}), 400

        mode = str(payload.get("routing_mode", "weighted")).lower()
        if mode not in {"weighted", "mod2"}:
            return jsonify({"error": "routing_mode must be 'weighted' or 'mod2'"}), 400

        with state_lock:
            state["traffic_b"] = 0.5 if mode == "mod2" else traffic_b
            state["routing_mode"] = mode
            res = {
                "status": "updated",
                "traffic_b": state["traffic_b"],
                "traffic_a": round(1.0 - state["traffic_b"], 4),
                "routing_mode": state["routing_mode"],
            }
        return jsonify(res), 200

    @app.post("/reload")
    def reload_models():
        new_models = _load_models_from_mlflow(tracking_uri, model_name)
        with state_lock:
            state["models"] = new_models
        return (
            jsonify(
                {
                    "status": "reloaded",
                    "variants": {
                        k: {"version": v["version"], "stage": v["stage"], "alias": v["alias"]}
                        for k, v in new_models.items()
                    },
                }
            ),
            200,
        )

    @app.post("/reset_logs")
    def reset_logs():
        logger.reset()
        return jsonify({"status": "logs_cleared"}), 200

    @app.get("/metrics")
    def metrics():
        return jsonify(logger.summary()), 200

    @app.post("/predict")
    def predict():
        payload = request.get_json(force=True, silent=False) or {}
        if "user_id" not in payload or "features" not in payload:
            return jsonify({"error": "Expected JSON keys: user_id, features"}), 400

        user_id = int(payload["user_id"])
        features = payload["features"]
        if not isinstance(features, dict):
            return jsonify({"error": "features must be a JSON object"}), 400

        phase = str(payload.get("phase", "default"))
        y_true_raw = payload.get("y_true")
        y_true = int(y_true_raw) if y_true_raw is not None else None
        req_id = str(payload.get("request_id") or uuid.uuid4())

        with state_lock:
            traffic_b = state["traffic_b"]
            mode = state["routing_mode"]
            thr = state["threshold"]
            variant = choose_variant(user_id=user_id, traffic_b=traffic_b, mode=mode)
            entry = state["models"][variant]

        t0 = time.perf_counter()
        X_df = pd.DataFrame([features])
        proba = float(entry["model"].predict_proba(X_df)[:, 1][0])
        prediction = int(proba >= thr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        log_row = {
            "request_id": req_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "user_id": user_id,
            "model_name": entry["model_name"],
            "model_version": entry["version"],
            "stage": entry["stage"],
            "variant": variant,
            "traffic_b": traffic_b,
            "routing_mode": mode,
            "features_json": json.dumps(features, ensure_ascii=False),
            "prediction": prediction,
            "proba": round(proba, 6),
            "latency_ms": round(latency_ms, 3),
            "y_true": y_true,
        }
        logger.log(log_row)

        return (
            jsonify(
                {
                    "request_id": req_id,
                    "user_id": user_id,
                    "phase": phase,
                    "variant": variant,
                    "model_name": entry["model_name"],
                    "model_version": entry["version"],
                    "stage": entry["stage"],
                    "prediction": prediction,
                    "proba": round(proba, 6),
                    "latency_ms": round(latency_ms, 3),
                }
            ),
            200,
        )

    return app


def main() -> None:
    cfg = load_config()
    host = cfg["ab_test"]["router_host"]
    port = int(os.getenv("FLASK_PORT", cfg["ab_test"]["router_port"]))
    app = create_app(cfg=cfg)
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
