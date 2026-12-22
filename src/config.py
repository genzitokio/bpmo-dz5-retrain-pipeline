"""Central configuration loader combining configs/config.yaml and .env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and apply environment variable overrides."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    cfg["project_root"] = str(PROJECT_ROOT)
    cfg["mlflow_tracking_uri"] = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
    cfg["automl"]["mlflow_experiment_name"] = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", cfg["automl"]["mlflow_experiment_name"]
    )
    cfg["automl"]["registered_model_name"] = os.getenv(
        "REGISTERED_MODEL_NAME", cfg["automl"]["registered_model_name"]
    )
    cfg["drift"]["psi_threshold"] = float(os.getenv("PSI_THRESHOLD", cfg["drift"]["psi_threshold"]))
    cfg["drift"]["ks_alpha"] = float(os.getenv("KS_ALPHA", cfg["drift"]["ks_alpha"]))
    cfg["drift"]["min_drifted_features"] = int(
        os.getenv("MIN_DRIFTED_FEATURES", cfg["drift"]["min_drifted_features"])
    )
    cfg["ab_test"]["router_host"] = os.getenv("FLASK_HOST", cfg["ab_test"]["router_host"])
    cfg["ab_test"]["router_port"] = int(os.getenv("FLASK_PORT", cfg["ab_test"]["router_port"]))
    cfg["ab_test"]["default_traffic_b"] = float(
        os.getenv("AB_DEFAULT_SPLIT_B", cfg["ab_test"]["default_traffic_b"])
    )
    cfg["paths"]["ab_sqlite"] = os.getenv("AB_LOG_DB", cfg["paths"]["ab_sqlite"])
    cfg["paths"]["ab_csv"] = os.getenv("AB_LOG_CSV", cfg["paths"]["ab_csv"])
    return cfg


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
