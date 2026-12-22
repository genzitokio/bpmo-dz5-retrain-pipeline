"""Stage 1: Data drift detector using PSI, Kolmogorov-Smirnov test, and mean/median shifts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import load_config, resolve_path


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Compute Population Stability Index (PSI) for a numeric feature.

    Handles heavy zero-inflation/ties cleanly by deduplicating quantile bin edges.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Low-cardinality numeric feature (e.g. pdays mostly -1): use exact value shares
        cats = sorted(set(np.unique(ref)).union(set(np.unique(cur))))
        ref_counts = np.array([(ref == c).sum() for c in cats], dtype=float)
        cur_counts = np.array([(cur == c).sum() for c in cats], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), eps, None)
    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi_val, 0.0)


def compute_categorical_psi(reference: pd.Series, current: pd.Series, eps: float = 1e-4) -> float:
    """Compute PSI for a categorical feature across union of categories."""
    ref_s = reference.astype(str)
    cur_s = current.astype(str)
    cats = sorted(set(ref_s.unique()).union(set(cur_s.unique())))
    ref_dist = ref_s.value_counts(normalize=True)
    cur_dist = cur_s.value_counts(normalize=True)

    psi = 0.0
    for c in cats:
        p_ref = max(float(ref_dist.get(c, 0.0)), eps)
        p_cur = max(float(cur_dist.get(c, 0.0)), eps)
        psi += (p_cur - p_ref) * np.log(p_cur / p_ref)
    return float(max(psi, 0.0))


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    label: str = "current",
) -> dict[str, Any]:
    """Run PSI, KS-test, and mean/median shift analysis across numeric and categorical features."""
    cfg = cfg or load_config()
    drift_cfg = cfg["drift"]
    psi_thr = float(drift_cfg["psi_threshold"])
    ks_alpha = float(drift_cfg["ks_alpha"])
    n_bins = int(drift_cfg["n_bins"])
    min_drifted = int(drift_cfg["min_drifted_features"])

    num_cols = [c for c in drift_cfg["numeric_features"] if c in reference_df.columns and c in current_df.columns]
    target_col = cfg["project"]["target_col"]
    cat_cols = [
        c
        for c in reference_df.columns
        if c not in num_cols and c != target_col and c != "user_id" and c in current_df.columns
    ]

    numeric_report: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in num_cols:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        psi = compute_psi(ref_vals, cur_vals, n_bins=n_bins)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        ref_mean, cur_mean = float(np.mean(ref_vals)), float(np.mean(cur_vals))
        ref_med, cur_med = float(np.median(ref_vals)), float(np.median(cur_vals))
        ref_std = float(np.std(ref_vals)) if np.std(ref_vals) > 0 else 1.0
        mean_shift_std = abs(cur_mean - ref_mean) / ref_std

        is_drifted = bool(psi > psi_thr)
        if is_drifted:
            drifted_features.append(col)

        numeric_report[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": float(ks_p),
            "ref_mean": round(ref_mean, 4),
            "cur_mean": round(cur_mean, 4),
            "mean_diff": round(cur_mean - ref_mean, 4),
            "mean_shift_std": round(float(mean_shift_std), 4),
            "ref_median": round(ref_med, 4),
            "cur_median": round(cur_med, 4),
            "median_diff": round(cur_med - ref_med, 4),
            "ks_significant": bool(ks_p < ks_alpha),
            "drifted_psi": is_drifted,
        }

    categorical_report: dict[str, dict[str, Any]] = {}
    for col in cat_cols:
        psi = compute_categorical_psi(reference_df[col], current_df[col])
        is_drifted = bool(psi > psi_thr)
        if is_drifted:
            drifted_features.append(col)
        categorical_report[col] = {
            "psi": round(psi, 4),
            "drifted_psi": is_drifted,
        }

    target_shift = None
    if target_col in reference_df.columns and target_col in current_df.columns:
        ref_rate = float(reference_df[target_col].mean())
        cur_rate = float(current_df[target_col].mean())
        target_shift = {
            "ref_positive_rate": round(ref_rate, 5),
            "cur_positive_rate": round(cur_rate, 5),
            "abs_diff": round(cur_rate - ref_rate, 5),
            "relative_change_pct": round((cur_rate - ref_rate) / max(ref_rate, 1e-9) * 100.0, 2),
        }

    all_psi = [v["psi"] for v in numeric_report.values()] + [v["psi"] for v in categorical_report.values()]
    max_psi = max(all_psi) if all_psi else 0.0
    drift_detected = len(drifted_features) >= min_drifted

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "thresholds": {
            "psi_threshold": psi_thr,
            "ks_alpha": ks_alpha,
            "min_drifted_features": min_drifted,
        },
        "max_psi": round(float(max_psi), 4),
        "n_drifted_features": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_detected": drift_detected,
        "action": "trigger_retraining" if drift_detected else "skip_retraining",
        "target_shift": target_shift,
        "numeric_features": numeric_report,
        "categorical_features": categorical_report,
    }


def run_drift_cli(
    reference_path: str | Path,
    current_path: str | Path,
    output_path: str | Path,
    label: str = "current",
) -> dict[str, Any]:
    cfg = load_config()
    ref_df = pd.read_csv(resolve_path(reference_path))
    cur_df = pd.read_csv(resolve_path(current_path))
    report = detect_drift(ref_df, cur_df, cfg=cfg, label=label)
    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PSI + KS drift detector.")
    parser.add_argument("--reference", default="data/train_ref.csv")
    parser.add_argument("--current", default="data/current_drifted.csv")
    parser.add_argument("--output", default="reports/drift_drifted.json")
    parser.add_argument("--label", default="current_drifted")
    args = parser.parse_args()

    report = run_drift_cli(args.reference, args.current, args.output, label=args.label)
    print(
        f"[DRIFT:{report['label']}] drift_detected={report['drift_detected']} "
        f"action={report['action']} max_psi={report['max_psi']} "
        f"drifted={report['drifted_features']}"
    )


if __name__ == "__main__":
    main()
