"""Stage 5: Comprehensive A/B log analysis (ML metrics, statistical tests, business KPIs, Go/No-Go)
with automatic MLflow Registry promotion from Staging -> Production when criteria pass.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from src.config import load_config, resolve_path
from src.registry import export_registry_snapshot, get_client, promote_staging_to_production


def _bootstrap_metric_diff_ci(
    y_a: np.ndarray,
    p_a: np.ndarray,
    y_b: np.ndarray,
    p_b: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    na, nb = len(y_a), len(y_b)
    for i in range(n_boot):
        ia = rng.integers(0, na, size=na)
        ib = rng.integers(0, nb, size=nb)
        diffs[i] = metric_fn(y_b[ib], p_b[ib]) - metric_fn(y_a[ia], p_a[ia])
    mean_diff = float(np.mean(diffs))
    ci_lo, ci_hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
    # Two-sided bootstrap p-value under H0: diff == 0
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "diff_b_minus_a": round(mean_diff, 5),
        "ci95_low": round(ci_lo, 5),
        "ci95_high": round(ci_hi, 5),
        "p_value_bootstrap": round(min(max(p_two, 1.0 / n_boot), 1.0), 5),
    }


def _compute_variant_metrics(df: pd.DataFrame, rev_per_deposit: float, contact_cost: float) -> dict[str, Any]:
    y_true = df["y_true"].astype(int).values
    y_pred = df["prediction"].astype(int).values
    y_proba = df["proba"].astype(float).values
    latency = df["latency_ms"].astype(float).values

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    n = len(y_true)
    n_pos_true = tp + fn
    n_contacted = tp + fp

    # Business KPIs:
    # Each predicted=1 triggers an outreach campaign call costing contact_cost.
    # Each true deposit captured (TP) yields revenue_per_deposit.
    gross_revenue = tp * rev_per_deposit
    campaign_cost = n_contacted * contact_cost
    net_revenue = gross_revenue - campaign_cost
    net_rev_per_1k = (net_revenue / max(n, 1)) * 1000.0
    conv_rate_contacted = tp / max(n_contacted, 1) if n_contacted > 0 else 0.0
    engagement_recall = tp / max(n_pos_true, 1) if n_pos_true > 0 else 0.0
    roi = (gross_revenue - campaign_cost) / max(campaign_cost, 1.0) if campaign_cost > 0 else 0.0

    # Wilson 95% CI on accuracy
    acc = float(accuracy_score(y_true, y_pred))
    acc_lo, acc_hi = proportion_confint(int((y_true == y_pred).sum()), n, alpha=0.05, method="wilson")

    return {
        "n_requests": int(n),
        "model_version": str(df["model_version"].iloc[0]),
        "stage": str(df["stage"].iloc[0]),
        "ml_metrics": {
            "accuracy": round(acc, 5),
            "accuracy_ci95": [round(float(acc_lo), 5), round(float(acc_hi), 5)],
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
            "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 5),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "latency_ms": {
            "mean": round(float(np.mean(latency)), 3),
            "p50": round(float(np.median(latency)), 3),
            "p95": round(float(np.quantile(latency, 0.95)), 3),
        },
        "business_metrics": {
            "contacted_users": int(n_contacted),
            "contact_rate_pct": round(n_contacted / max(n, 1) * 100.0, 2),
            "deposits_captured_tp": int(tp),
            "missed_deposits_fn": int(fn),
            "wasted_contacts_fp": int(fp),
            "conversion_rate_contacted_pct": round(conv_rate_contacted * 100.0, 2),
            "engagement_capture_rate_pct": round(engagement_recall * 100.0, 2),
            "gross_revenue": round(gross_revenue, 2),
            "campaign_cost": round(campaign_cost, 2),
            "net_revenue": round(net_revenue, 2),
            "net_revenue_per_1000": round(net_rev_per_1k, 2),
            "roi": round(roi, 3),
        },
    }


def analyze_ab_logs(auto_promote: bool = True) -> dict[str, Any]:
    cfg = load_config()
    sqlite_path = resolve_path(cfg["paths"]["ab_sqlite"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(sqlite_path) as conn:
        df = pd.read_sql_query("SELECT * FROM ab_requests", conn)

    if df.empty:
        raise RuntimeError(f"No rows found in {sqlite_path}")

    df_labeled = df.dropna(subset=["y_true"]).copy()
    df_labeled["y_true"] = df_labeled["y_true"].astype(int)

    rev_dep = float(cfg["business"]["revenue_per_deposit"])
    cost_c = float(cfg["business"]["contact_cost"])
    alpha = float(cfg["ab_test"]["alpha"])
    min_req = int(cfg["ab_test"]["min_requests_per_variant"])

    df_a = df_labeled[df_labeled["variant"] == "A"].copy()
    df_b = df_labeled[df_labeled["variant"] == "B"].copy()

    # Check phase split shares (for Stage 4 verification)
    phase_summary = {}
    for phase_name, grp in df.groupby("phase"):
        vc = grp["variant"].value_counts().to_dict()
        total_p = len(grp)
        phase_summary[phase_name] = {
            "total": int(total_p),
            "count_a": int(vc.get("A", 0)),
            "count_b": int(vc.get("B", 0)),
            "share_a_pct": round(vc.get("A", 0) / max(total_p, 1) * 100.0, 2),
            "share_b_pct": round(vc.get("B", 0) / max(total_p, 1) * 100.0, 2),
            "avg_latency_a_ms": round(float(grp[grp["variant"] == "A"]["latency_ms"].mean()), 3),
            "avg_latency_b_ms": round(float(grp[grp["variant"] == "B"]["latency_ms"].mean()), 3),
        }

    metrics_a = _compute_variant_metrics(df_a, rev_dep, cost_c)
    metrics_b = _compute_variant_metrics(df_b, rev_dep, cost_c)

    # Per-request realized net revenue for Welch's t-test
    rev_a = (df_a["y_true"] * df_a["prediction"] * rev_dep - df_a["prediction"] * cost_c).values
    rev_b = (df_b["y_true"] * df_b["prediction"] * rev_dep - df_b["prediction"] * cost_c).values

    # Statistical tests
    # 1. Welch t-test on expected net revenue per applicant
    t_rev, p_rev = ttest_ind(rev_b, rev_a, equal_var=False)
    # 2. Welch t-test on predicted probability calibration separation (proba on true positives)
    t_proba_pos, p_proba_pos = ttest_ind(
        df_b.loc[df_b["y_true"] == 1, "proba"].values,
        df_a.loc[df_a["y_true"] == 1, "proba"].values,
        equal_var=False,
    )
    # 3. Welch t-test on inference latency
    t_lat, p_lat = ttest_ind(df_b["latency_ms"].values, df_a["latency_ms"].values, equal_var=False)

    # 4. Chi-square test on correct vs incorrect classifications
    correct_a = int((df_a["y_true"] == df_a["prediction"]).sum())
    wrong_a = len(df_a) - correct_a
    correct_b = int((df_b["y_true"] == df_b["prediction"]).sum())
    wrong_b = len(df_b) - correct_b
    chi2_acc, p_chi2_acc, _, _ = chi2_contingency([[correct_a, wrong_a], [correct_b, wrong_b]])

    # 5. Chi-square test on captured conversions (TP vs non-TP among all applicants)
    tp_a = metrics_a["business_metrics"]["deposits_captured_tp"]
    tp_b = metrics_b["business_metrics"]["deposits_captured_tp"]
    chi2_conv, p_chi2_conv, _, _ = chi2_contingency([[tp_a, len(df_a) - tp_a], [tp_b, len(df_b) - tp_b]])

    # 6. Two-proportion z-test on overall accuracy & capture rate (TP / total positive)
    z_acc, p_z_acc = proportions_ztest([correct_b, correct_a], [len(df_b), len(df_a)])
    pos_a = int(df_a["y_true"].sum())
    pos_b = int(df_b["y_true"].sum())
    z_recall, p_z_recall = proportions_ztest([tp_b, tp_a], [pos_b, pos_a])

    # 7. Bootstrap 95% CIs on F1 and ROC-AUC deltas (B - A)
    f1_boot = _bootstrap_metric_diff_ci(
        df_a["y_true"].values,
        df_a["prediction"].values,
        df_b["y_true"].values,
        df_b["prediction"].values,
        lambda yt, yp: f1_score(yt, yp, zero_division=0),
    )
    auc_boot = _bootstrap_metric_diff_ci(
        df_a["y_true"].values,
        df_a["proba"].values,
        df_b["y_true"].values,
        df_b["proba"].values,
        roc_auc_score,
    )

    stats_tests = {
        "ttest_net_revenue_per_user": {
            "t_stat": round(float(t_rev), 4),
            "p_value": float(p_rev),
            "mean_a": round(float(np.mean(rev_a)), 4),
            "mean_b": round(float(np.mean(rev_b)), 4),
            "significant_005": bool(p_rev < alpha),
        },
        "ttest_positive_class_proba": {
            "t_stat": round(float(t_proba_pos), 4),
            "p_value": float(p_proba_pos),
            "significant_005": bool(p_proba_pos < alpha),
        },
        "ttest_latency_ms": {
            "t_stat": round(float(t_lat), 4),
            "p_value": float(p_lat),
            "significant_005": bool(p_lat < alpha),
        },
        "chi2_accuracy": {
            "chi2_stat": round(float(chi2_acc), 4),
            "p_value": float(p_chi2_acc),
            "significant_005": bool(p_chi2_acc < alpha),
        },
        "chi2_captured_deposits": {
            "chi2_stat": round(float(chi2_conv), 4),
            "p_value": float(p_chi2_conv),
            "significant_005": bool(p_chi2_conv < alpha),
        },
        "ztest_accuracy": {
            "z_stat": round(float(z_acc), 4),
            "p_value": float(p_z_acc),
            "significant_005": bool(p_z_acc < alpha),
        },
        "ztest_recall": {
            "z_stat": round(float(z_recall), 4),
            "p_value": float(p_z_recall),
            "significant_005": bool(p_z_recall < alpha),
        },
        "bootstrap_f1_diff": f1_boot,
        "bootstrap_roc_auc_diff": auc_boot,
    }

    # Go / No-Go decision gate
    f1_delta = metrics_b["ml_metrics"]["f1"] - metrics_a["ml_metrics"]["f1"]
    auc_delta = metrics_b["ml_metrics"]["roc_auc"] - metrics_a["ml_metrics"]["roc_auc"]
    rev_delta_1k = (
        metrics_b["business_metrics"]["net_revenue_per_1000"]
        - metrics_a["business_metrics"]["net_revenue_per_1000"]
    )
    sample_ok = len(df_a) >= min_req and len(df_b) >= min_req
    ml_improved = f1_delta > 0 and auc_delta > 0
    stat_sig = bool(
        f1_boot["p_value_bootstrap"] < alpha
        or p_z_recall < alpha
        or p_chi2_conv < alpha
        or p_rev < alpha
    )
    business_ok = rev_delta_1k > 0

    go_decision = bool(sample_ok and ml_improved and stat_sig and business_ok)
    reasons = [
        f"Sample size >= {min_req}/variant: {sample_ok} (A={len(df_a)}, B={len(df_b)})",
        f"ML improvement (F1 & ROC-AUC): {ml_improved} (dF1={f1_delta:+.4f}, dAUC={auc_delta:+.4f})",
        f"Statistical significance (alpha={alpha}): {stat_sig} (p_boot_F1={f1_boot['p_value_bootstrap']:.5f}, p_z_recall={p_z_recall:.5f}, p_ttest_rev={p_rev:.5f})",
        f"Business gain (net revenue/1k): {business_ok} ({rev_delta_1k:+.2f} {cfg['business']['currency']}/1000)",
    ]

    promotion_result = {"status": "SKIPPED_NO_GO"}
    if go_decision and auto_promote:
        client = get_client(cfg["mlflow_tracking_uri"])
        promotion_result = promote_staging_to_production(
            client=client,
            model_name=cfg["automl"]["registered_model_name"],
            new_version=metrics_b["model_version"],
            ab_decision_summary={
                "p_value_f1_or_acc": round(float(f1_boot["p_value_bootstrap"]), 5),
                "f1_delta": round(float(f1_delta), 5),
                "net_revenue_per_1000_delta": round(float(rev_delta_1k), 2),
            },
        )
        export_registry_snapshot(
            client,
            cfg["automl"]["registered_model_name"],
            reports_dir / "registry_state_after_ab.json",
        )

    report = {
        "total_logged_requests": int(len(df)),
        "currency": cfg["business"]["currency"],
        "business_assumptions": {
            "revenue_per_deposit": rev_dep,
            "contact_cost": cost_c,
            "decision_threshold": float(cfg["business"]["decision_threshold"]),
        },
        "phase_traffic_summary": phase_summary,
        "variant_A_production": metrics_a,
        "variant_B_staging": metrics_b,
        "deltas_B_minus_A": {
            "accuracy": round(metrics_b["ml_metrics"]["accuracy"] - metrics_a["ml_metrics"]["accuracy"], 5),
            "precision": round(metrics_b["ml_metrics"]["precision"] - metrics_a["ml_metrics"]["precision"], 5),
            "recall": round(metrics_b["ml_metrics"]["recall"] - metrics_a["ml_metrics"]["recall"], 5),
            "f1": round(f1_delta, 5),
            "roc_auc": round(auc_delta, 5),
            "net_revenue_per_1000": round(rev_delta_1k, 2),
            "conversion_rate_pp": round(
                metrics_b["business_metrics"]["conversion_rate_contacted_pct"]
                - metrics_a["business_metrics"]["conversion_rate_contacted_pct"],
                2,
            ),
            "engagement_rate_pp": round(
                metrics_b["business_metrics"]["engagement_capture_rate_pct"]
                - metrics_a["business_metrics"]["engagement_capture_rate_pct"],
                2,
            ),
        },
        "statistical_tests": stats_tests,
        "decision": {
            "verdict": "GO_PROMOTE_TO_PRODUCTION" if go_decision else "NO_GO_KEEP_PRODUCTION",
            "go": go_decision,
            "criteria": reasons,
        },
        "mlflow_promotion": promotion_result,
    }

    out_path = reports_dir / "ab_analysis.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[AB-ANALYSIS] Verdict={report['decision']['verdict']} | "
        f"A(v{metrics_a['model_version']}) F1={metrics_a['ml_metrics']['f1']:.4f} AUC={metrics_a['ml_metrics']['roc_auc']:.4f} | "
        f"B(v{metrics_b['model_version']}) F1={metrics_b['ml_metrics']['f1']:.4f} AUC={metrics_b['ml_metrics']['roc_auc']:.4f} | "
        f"dRev/1k={rev_delta_1k:+.2f} {cfg['business']['currency']} | "
        f"p_boot_F1={f1_boot['p_value_bootstrap']:.5f} p_ttest_rev={p_rev:.5f}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Flask A/B logs and promote if GO.")
    parser.add_argument("--no-promote", action="store_true", help="Do not mutate MLflow Registry.")
    args = parser.parse_args()
    analyze_ab_logs(auto_promote=not args.no_promote)


if __name__ == "__main__":
    main()
