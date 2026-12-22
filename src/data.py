"""Download and prepare Bank Marketing (OpenML 1461) dataset with real temporal regime drift.

Anti-leakage note: the `duration` column (call length in seconds) is dropped immediately
because it is unknown prior to placing a call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

from src.config import load_config, resolve_path

OPENML_COLUMN_MAP = {
    "V1": "age",
    "V2": "job",
    "V3": "marital",
    "V4": "education",
    "V5": "default",
    "V6": "balance",
    "V7": "housing",
    "V8": "loan",
    "V9": "contact",
    "V10": "day",
    "V11": "month",
    "V12": "duration",
    "V13": "campaign",
    "V14": "pdays",
    "V15": "previous",
    "V16": "poutcome",
}

NUMERIC_COLS = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_COLS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]

# Early high-volume cold campaign months vs. later targeted campaign wave
BASELINE_MONTHS = ["may", "jun", "jul", "aug"]
SHIFTED_MONTHS = ["sep", "oct", "nov", "dec", "feb", "mar", "apr", "jan"]


def _normalize_openml_bank(raw_df: pd.DataFrame, target_series: pd.Series) -> pd.DataFrame:
    df = raw_df.copy()
    if set(OPENML_COLUMN_MAP.keys()).issubset(df.columns):
        df = df.rename(columns=OPENML_COLUMN_MAP)

    # Convert target strictly by minority class = positive deposit subscription ("yes", ~11.7%)
    t_str = target_series.astype(str).str.strip().str.lower()
    unique_vals = sorted(t_str.unique().tolist())
    if set(unique_vals) == {"no", "yes"}:
        y = (t_str == "yes").astype(int)
    else:
        counts = t_str.value_counts()
        minority_label = counts.idxmin()
        y = (t_str == minority_label).astype(int)

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["y"] = y.values
    return df


def prepare_datasets(cfg: dict[str, Any] | None = None, force: bool = False) -> dict[str, Any]:
    """Fetch OpenML 1461 and write disjoint train_ref, current_clean, current_drifted, and ab_test CSVs."""
    cfg = cfg or load_config()
    data_dir = resolve_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "raw": data_dir / "bank_marketing_full.csv",
        "train_ref": data_dir / "train_ref.csv",
        "current_clean": data_dir / "current_clean.csv",
        "current_drifted": data_dir / "current_drifted.csv",
        "ab_test": data_dir / "ab_test.csv",
    }

    manifest_path = data_dir / "dataset_manifest.json"
    if not force and all(p.exists() for p in outputs.values()) and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    bunch = fetch_openml(data_id=1461, as_frame=True, parser="auto")
    df = _normalize_openml_bank(bunch.data, bunch.target)

    # Sanity checks on real Bank Marketing dataset
    assert len(df) == 45211, f"Unexpected row count: {len(df)}"
    pos_rate = float(df["y"].mean())
    assert 0.10 < pos_rate < 0.14, f"Unexpected positive rate: {pos_rate:.4f}"

    # Drop target-leakage column before splitting
    drop_cols = [c for c in cfg["project"]["drop_leakage_cols"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    # Also drop 'month' from modeling? Keep month for audit in separate manifest; drop month from features
    # so models cannot trivially memorize the campaign month and must learn customer/channel signals.
    df.to_csv(outputs["raw"], index=False)

    rng = np.random.default_rng(int(cfg["project"]["random_state"]))

    early_df = df[df["month"].isin(BASELINE_MONTHS)].copy().reset_index(drop=True)
    late_df = df[df["month"].isin(SHIFTED_MONTHS)].copy().reset_index(drop=True)

    # Drop 'month' from train/eval feature matrices to prevent trivial calendar shortcutting
    early_df = early_df.drop(columns=["month"])
    late_df = late_df.drop(columns=["month"])

    # Stratified-preserving random permutation within each regime
    early_idx = rng.permutation(len(early_df))
    late_idx = rng.permutation(len(late_df))

    # Disjoint splits:
    # - train_ref: 4500 rows (early regime -> baseline Model A)
    # - current_clean: 1500 rows (early regime -> verifies Airflow DAG skips retraining)
    # - current_drifted: 4500 rows (shifted regime -> triggers Airflow drift alert & PyCaret retrain)
    # - ab_test: 2000 rows (shifted regime, strictly held out -> Flask A/B live traffic + Stage 5 stats)
    train_ref = early_df.iloc[early_idx[:4500]].reset_index(drop=True)
    current_clean = early_df.iloc[early_idx[4500:6000]].reset_index(drop=True)
    current_drifted = late_df.iloc[late_idx[:4500]].reset_index(drop=True)
    ab_test = late_df.iloc[late_idx[4500:6500]].reset_index(drop=True)

    # Attach stable applicant IDs for deterministic A/B routing audit
    ab_test.insert(0, "user_id", np.arange(100000, 100000 + len(ab_test)))

    train_ref.to_csv(outputs["train_ref"], index=False)
    current_clean.to_csv(outputs["current_clean"], index=False)
    current_drifted.to_csv(outputs["current_drifted"], index=False)
    ab_test.to_csv(outputs["ab_test"], index=False)

    manifest = {
        "dataset": "bank-marketing (OpenML 1461)",
        "total_rows": int(len(df)),
        "dropped_columns": drop_cols + ["month"],
        "drift_type": "real_temporal_campaign_regime_shift (no synthetic label modification)",
        "baseline_months": BASELINE_MONTHS,
        "shifted_months": SHIFTED_MONTHS,
        "overall_positive_rate": round(pos_rate, 5),
        "splits": {
            "train_ref": {
                "rows": int(len(train_ref)),
                "positive_rate": round(float(train_ref["y"].mean()), 5),
                "mean_age": round(float(train_ref["age"].mean()), 2),
                "mean_balance": round(float(train_ref["balance"].mean()), 2),
                "mean_campaign": round(float(train_ref["campaign"].mean()), 2),
                "mean_pdays": round(float(train_ref["pdays"].mean()), 2),
                "mean_previous": round(float(train_ref["previous"].mean()), 2),
            },
            "current_clean": {
                "rows": int(len(current_clean)),
                "positive_rate": round(float(current_clean["y"].mean()), 5),
                "mean_age": round(float(current_clean["age"].mean()), 2),
                "mean_balance": round(float(current_clean["balance"].mean()), 2),
                "mean_campaign": round(float(current_clean["campaign"].mean()), 2),
                "mean_pdays": round(float(current_clean["pdays"].mean()), 2),
                "mean_previous": round(float(current_clean["previous"].mean()), 2),
            },
            "current_drifted": {
                "rows": int(len(current_drifted)),
                "positive_rate": round(float(current_drifted["y"].mean()), 5),
                "mean_age": round(float(current_drifted["age"].mean()), 2),
                "mean_balance": round(float(current_drifted["balance"].mean()), 2),
                "mean_campaign": round(float(current_drifted["campaign"].mean()), 2),
                "mean_pdays": round(float(current_drifted["pdays"].mean()), 2),
                "mean_previous": round(float(current_drifted["previous"].mean()), 2),
            },
            "ab_test": {
                "rows": int(len(ab_test)),
                "positive_rate": round(float(ab_test["y"].mean()), 5),
                "mean_age": round(float(ab_test["age"].mean()), 2),
                "mean_balance": round(float(ab_test["balance"].mean()), 2),
                "mean_campaign": round(float(ab_test["campaign"].mean()), 2),
                "mean_pdays": round(float(ab_test["pdays"].mean()), 2),
                "mean_previous": round(float(ab_test["previous"].mean()), 2),
            },
        },
        "feature_columns": [c for c in train_ref.columns if c != "y"],
    }

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (reports_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = prepare_datasets(force=True)
    print(json.dumps(result, indent=2, ensure_ascii=False))
