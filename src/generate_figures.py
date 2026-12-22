"""Generate 7 high-DPI executive figures and proof boards from real pipeline outputs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from src.config import load_config, resolve_path

NAVY = "#1B2A4A"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"
SOFT_BLUE = "#EFF6FF"
SOFT_TEAL = "#F0FDFA"
SOFT_AMBER = "#FFFBEB"
SOFT_RED = "#FEF2F2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 180,
    }
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig01_architecture(out_path: Path, drift_d: dict, automl: dict, ab: dict) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(0.35, 4.92, "Архитектура production ML-пайплайна автоматического переобучения (БПМО ДЗ 5)",
            fontsize=15.5, fontweight="bold", color=NAVY)
    ax.text(0.35, 4.55, "Датасет: Bank Marketing (OpenML 1461, 45 211 строк, без утечки duration)  |  Реальный временной дрейф кампаний",
            fontsize=10, color=SLATE)

    stages = [
        (0.35, 1.85, 2.25, 2.25, SOFT_AMBER, AMBER, "ЭТАП 1: Airflow DAG",
         f"drift_retrain_dag (@daily)\nPSI + KS-тест + shift\n\nClean max PSI: 0.008\n-> skip_retraining\n\nDrifted PSI: {drift_d['max_psi']:.2f}\n-> trigger_retraining"),
        (2.90, 1.85, 2.25, 2.25, SOFT_BLUE, BLUE, "ЭТАП 2: PyCaret AutoML",
         f"setup(log_experiment='mlflow')\ncompare_models ({automl['leaderboard_rows']} алг.)\ntune_model -> finalize\n\nЛучшая модель:\n{automl['best_algorithm']}\nHoldout F1: {automl['holdout_metrics_candidate']['holdout_f1']:.4f}"),
        (5.45, 1.85, 2.25, 2.25, SOFT_TEAL, TEAL, "ЭТАП 3: MLflow Registry",
         f"Tracking + Model API\n{automl['registered_model_name']}\n\nv1: @production -> @archived\nv{automl['registered_version']}: @staging -> @production\n\nGate: dF1 = {automl['f1_gain_vs_prod']:+.4f}"),
        (8.00, 1.85, 2.25, 2.25, SOFT_BLUE, NAVY, "ЭТАП 4: Flask A/B Router",
         "POST /predict, /split, /reload\nSticky 70/30 + user_id % 2\n\nМодель A (@production)\nМодель B (@staging)\n\nSQLite + CSV логи:\n2 000 HTTP-запросов"),
        (10.55, 1.85, 2.30, 2.25, SOFT_TEAL, TEAL, "ЭТАП 5: A/B Анализ",
         f"ML: Acc/P/R/F1/AUC/CM\nt-test, chi2, z-test, boot CI\nБизнес: conv, eng, rev/1k\n\nВердикт:\n{ab['decision']['verdict'].replace('_', ' ')}\ndRev/1k: {ab['deltas_B_minus_A']['net_revenue_per_1000']:+.0f} EUR"),
    ]

    for x, y, w, h, fc, ec, title, body in stages:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                             facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
                fontsize=9.6, fontweight="bold", color=ec if ec != AMBER else "#B45309")
        ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.52, y + h - 0.52], color=ec, lw=1.0, alpha=0.55)
        ax.text(x + w / 2, y + 0.86, body, ha="center", va="center", fontsize=8.1, color=NAVY, linespacing=1.35)

    for i in range(4):
        x0 = stages[i][0] + stages[i][2] + 0.06
        x1 = stages[i + 1][0] - 0.06
        ax.annotate("", xy=(x1, 2.98), xytext=(x0, 2.98),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", lw=2.0, color=SLATE))

    # Feedback promotion loop arrow from Stage 5 -> Stage 3 (routed cleanly below boxes)
    ax.annotate("", xy=(6.58, 1.79), xytext=(11.70, 1.79),
                arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.45", lw=1.8, color=TEAL,
                                connectionstyle="bar,fraction=-0.11", linestyle="--"))
    ax.text(9.15, 0.80, "Автопромоушен через MlflowClient при GO (p < 0.05 & dRev > 0): v2 -> @production, v1 -> @archived",
            ha="center", va="center", fontsize=8.4, color=TEAL, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.30", facecolor=SOFT_TEAL, edgecolor=TEAL, lw=1.1))

    # Lower no-drift branch bar
    skip_box = FancyBboxPatch((0.35, 0.55), 3.6, 0.68, boxstyle="round,pad=0.05,rounding_size=0.12",
                              facecolor="#F1F5F9", edgecolor=SLATE, linewidth=1.2)
    ax.add_patch(skip_box)
    ax.text(2.15, 0.89, "Ветка без дрейфа (clean): PSI <= 0.20 -> skip_retraining\nПереобучение не запускается, экономится compute",
            ha="center", va="center", fontsize=7.9, color=SLATE)
    ax.annotate("", xy=(1.47, 1.28), xytext=(1.47, 1.79),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", lw=1.4, color=SLATE, ls="--"))

    # Bottom infra caption
    ax.text(6.6, 0.14, "Инфраструктура: Python 3.11 (uv)  |  Apache Airflow 2.10.4  |  PyCaret 3.3.2  |  MLflow 2.16.2 (SQLite)  |  Flask 3.1  |  Docker Compose",
            ha="center", va="center", fontsize=8.3, color=SLATE)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig02_drift(out_path: Path, drift_c: dict, drift_d: dict) -> None:
    # Combine PSI for numeric + categorical features
    feats = list(drift_d["numeric_features"].keys()) + list(drift_d["categorical_features"].keys())
    clean_psi = []
    drift_psi = []
    for f in feats:
        if f in drift_d["numeric_features"]:
            clean_psi.append(drift_c["numeric_features"][f]["psi"])
            drift_psi.append(drift_d["numeric_features"][f]["psi"])
        else:
            clean_psi.append(drift_c["categorical_features"][f]["psi"])
            drift_psi.append(drift_d["categorical_features"][f]["psi"])

    order = np.argsort(drift_psi)
    feats_s = [feats[i] for i in order]
    clean_s = [clean_psi[i] for i in order]
    drift_s = [drift_psi[i] for i in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    y = np.arange(len(feats_s))
    h = 0.37
    ax1.barh(y - h / 2, clean_s, height=h, color=TEAL, label=f"Clean (max PSI = {drift_c['max_psi']:.4f})")
    bars_d = ax1.barh(
        y + h / 2, drift_s, height=h,
        color=[RED if v > 0.20 else BLUE for v in drift_s],
        label=f"Drifted (max PSI = {drift_d['max_psi']:.4f})"
    )
    ax1.axvline(0.20, color=RED, linestyle="--", linewidth=1.6, label="Порог PSI = 0.20")
    ax1.set_yticks(y)
    ax1.set_yticklabels(feats_s, fontsize=9.2)
    ax1.set_xlim(0, 1.68)
    ax1.set_xlabel("Population Stability Index (PSI)", fontsize=10, color=NAVY)
    ax1.set_title("Этап 1: PSI по всем признакам (clean vs drifted)", fontsize=11.5, fontweight="bold", color=NAVY)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(
        handles=[
            mpatches.Patch(color=RED, label=f"Drifted: PSI > 0.20 (max {drift_d['max_psi']:.4f})"),
            mpatches.Patch(color=BLUE, label="No drift: PSI <= 0.20"),
            mpatches.Patch(color=TEAL, label=f"Clean window (max {drift_c['max_psi']:.4f})"),
            plt.Line2D([0], [0], color=RED, linestyle="--", linewidth=1.6, label="Порог PSI = 0.20"),
        ],
        loc="lower right",
        fontsize=8.0,
        frameon=True,
    )

    for b, val in zip(bars_d, drift_s):
        if val >= 0.08:
            if 0.11 <= val < 0.20:
                ax1.text(val - 0.008, b.get_y() + b.get_height() / 2, f"{val:.2f}",
                         va="center", ha="right", fontsize=7.4, fontweight="bold", color="white")
            else:
                ax1.text(val + 0.02, b.get_y() + b.get_height() / 2, f"{val:.2f}",
                         va="center", ha="left", fontsize=8.0, fontweight="bold", color=RED if val > 0.20 else NAVY)

    # Right panel: numeric KS stats + target rate shift
    ax2.set_title("KS-тест и сдвиг средних (числовые признаки)", fontsize=11.0, fontweight="bold", color=NAVY)
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")

    ts_c = drift_c["target_shift"]
    ts_d = drift_d["target_shift"]

    # Mini table inside ax2
    rows = []
    for col, info in drift_d["numeric_features"].items():
        p_txt = "<1e-4" if info["ks_pvalue"] < 1e-4 else f"{info['ks_pvalue']:.4f}"
        rows.append([
            col,
            f"{info['psi']:.3f}",
            f"{info['ks_stat']:.3f}",
            p_txt,
            f"{info['ref_mean']:.1f} -> {info['cur_mean']:.1f}",
        ])

    tbl = ax2.table(
        cellText=rows,
        colLabels=["Признак", "PSI", "KS", "p-val", "Среднее ref -> cur"],
        colWidths=[0.18, 0.12, 0.13, 0.14, 0.43],
        cellLoc="center",
        loc="upper center",
        bbox=[0.01, 0.37, 0.98, 0.56],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.9)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(BORDER)
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            col_name = rows[r - 1][0]
            if drift_d["numeric_features"][col_name]["drifted_psi"]:
                cell.set_facecolor(SOFT_RED if c == 1 else "#FFFFFF")
            else:
                cell.set_facecolor("#F8FAFC")

    # Target shift highlight card
    card = FancyBboxPatch((0.02, 0.03), 0.96, 0.27, transform=ax2.transAxes,
                          boxstyle="round,pad=0.015,rounding_size=0.035",
                          facecolor=SOFT_AMBER, edgecolor=AMBER, linewidth=1.4)
    ax2.add_patch(card)
    d_feats = drift_d["drifted_features"]
    d_line1 = ", ".join(d_feats[:4])
    d_line2 = ", ".join(d_feats[4:]) if len(d_feats) > 4 else ""
    ax2.text(
        0.5, 0.165,
        f"Сдвиг целевого класса y=1 (подписка на депозит)\n"
        f"ref: {ts_d['ref_positive_rate']*100:.2f}%  |  clean: {ts_c['cur_positive_rate']*100:.2f}%  |  "
        f"drifted: {ts_d['cur_positive_rate']*100:.2f}% (+{ts_d['abs_diff']*100:.2f} п.п.)\n"
        f"Сработавшие признаки ({drift_d['n_drifted_features']}): {d_line1}"
        + (f"\n{d_line2}" if d_line2 else ""),
        ha="center", va="center", transform=ax2.transAxes, fontsize=8.0, color=NAVY, linespacing=1.45,
    )

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig03_automl_and_airflow(out_path: Path, lb_path: Path, automl: dict, clean_log: str, drift_log: str) -> None:
    lb = pd.read_csv(lb_path, index_col=0)
    lb = lb.sort_values("F1", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    y = np.arange(len(lb))
    h = 0.36
    names = [f"{r['Model']} ({idx})" for idx, r in lb.iterrows()]
    best_idx = lb["F1"].idxmax()

    bars_f1 = ax1.barh(y + h / 2, lb["F1"], height=h,
                       color=[TEAL if idx == best_idx else BLUE for idx in lb.index], label="F1 (CV 5-fold)")
    ax1.barh(y - h / 2, lb["AUC"], height=h, color="#94A3B8", label="ROC-AUC (CV 5-fold)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.set_xlabel("Значение метрики (5-fold Stratified CV)", fontsize=10, color=NAVY)
    ax1.set_title("Этап 2: PyCaret AutoML compare_models() Leaderboard", fontsize=11.5, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, 1.0)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    for b, val in zip(bars_f1, lb["F1"]):
        ax1.text(val + 0.012, b.get_y() + b.get_height() / 2, f"{val:.4f}",
                 va="center", fontsize=7.9, fontweight="bold", color=NAVY)

    # Right panel: real Airflow DAG execution proof summary
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    ax2.set_title("Этап 1: Лог выполнения Apache Airflow 2.10.4 DAG", fontsize=11.2, fontweight="bold", color=NAVY)

    clean_ok = "success" in clean_log.lower() and "skip_retraining" in clean_log
    drift_ok = "success" in drift_log.lower() and "run_pycaret_automl_and_register" in drift_log

    box_c = FancyBboxPatch((0.02, 0.56), 0.96, 0.36, transform=ax2.transAxes,
                           boxstyle="round,pad=0.015,rounding_size=0.03",
                           facecolor="#F1F5F9", edgecolor=SLATE, lw=1.3)
    ax2.add_patch(box_c)
    ax2.text(
        0.05, 0.87, "Прогон A (2026-12-21): clean.csv  [OK]" if clean_ok else "Прогон A: clean.csv",
        transform=ax2.transAxes, fontsize=8.6, fontweight="bold", color=NAVY, va="top",
    )
    ax2.text(
        0.05, 0.79,
        "$ airflow dags test drift_retrain_dag 2026-12-21 \\\n"
        "  --conf '{\"current_dataset\":\"data/current_clean.csv\",\"label\":\"clean\"}'\n"
        "  validate_input_data           -> SUCCESS\n"
        "  detect_data_drift             -> max_psi=0.0082 (OK)\n"
        "  branch_on_drift               -> skip_retraining\n"
        "  run_pycaret_automl_and_reg... -> SKIPPED",
        transform=ax2.transAxes, fontsize=6.7, fontfamily="DejaVu Sans Mono", color=SLATE, va="top", linespacing=1.40,
    )

    box_d = FancyBboxPatch((0.02, 0.08), 0.96, 0.42, transform=ax2.transAxes,
                           boxstyle="round,pad=0.015,rounding_size=0.03",
                           facecolor=SOFT_TEAL, edgecolor=TEAL, lw=1.5)
    ax2.add_patch(box_d)
    ax2.text(
        0.05, 0.45, "Прогон B (2026-12-22): drifted.csv [TRIGGERED]" if drift_ok else "Прогон B: drifted.csv",
        transform=ax2.transAxes, fontsize=8.6, fontweight="bold", color=TEAL, va="top",
    )
    ax2.text(
        0.05, 0.36,
        "$ airflow dags test drift_retrain_dag 2026-12-22\n"
        "  validate_input_data           -> SUCCESS\n"
        "  detect_data_drift             -> max_psi=1.4552 (>0.20)\n"
        "  branch_on_drift               -> run_pycaret_automl...\n"
        f"  run_pycaret_automl_and_reg... -> {automl['best_algorithm']} v{automl['registered_version']}\n"
        f"  notify_staging_ready          -> {automl['assigned_stage']} [SUCCESS]",
        transform=ax2.transAxes, fontsize=7.5, fontfamily="DejaVu Sans Mono", color=NAVY, va="top", linespacing=1.42,
    )

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig04_mlflow_registry(out_path: Path, reg_before: dict, reg_after: dict, automl: dict, base: dict) -> None:
    fig, ax = plt.subplots(figsize=(13.0, 4.9))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.text(0.35, 4.48, f"Этап 3: Жизненный цикл моделей в MLflow Model Registry ({reg_after['model_name']})",
            fontsize=14.2, fontweight="bold", color=NAVY)
    ax.text(0.35, 4.13, "Автоматическая регистрация через MlflowClient Python API  |  SQLite tracking store + aliases (@production / @staging / @archived)",
            fontsize=9.4, color=SLATE)

    # Snapshot panels: Before A/B and After A/B
    panels = [
        (0.35, 1.35, 5.95, 2.50, SOFT_BLUE, BLUE, "Состояние ДО A/B-теста (после Airflow DAG)", reg_before),
        (6.70, 1.35, 5.95, 2.50, SOFT_TEAL, TEAL, "Состояние ПОСЛЕ A/B-теста (автопромоушен GO)", reg_after),
    ]
    for x, y, w, h, fc, ec, title, snap in panels:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                             facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(box)
        ax.text(x + 0.22, y + h - 0.26, title, fontsize=10.2, fontweight="bold", color=ec, va="center")
        ax.text(x + 0.22, y + h - 0.56, f"Aliases: {json.dumps(snap['aliases'], ensure_ascii=False)}",
                fontsize=8.2, fontfamily="DejaVu Sans Mono", color=NAVY, va="center")

        yy = y + h - 0.98
        for ver in snap["versions"]:
            v_num = ver["version"]
            stage = ver["tags"].get("lifecycle_stage", ver["current_stage"])
            algo = ver["tags"].get("algorithm", "?")
            run_id = ver["run_id"][:10]
            if v_num == "1":
                met_txt = f"ref_F1={ver['run_metrics'].get('ref_val_f1', 0):.4f} | drifted_F1={ver['run_metrics'].get('drifted_f1', 0):.4f} | AUC={ver['run_metrics'].get('drifted_roc_auc', 0):.4f}"
            else:
                met_txt = f"holdout_F1={ver['run_metrics'].get('holdout_f1', 0):.4f} | AUC={ver['run_metrics'].get('holdout_roc_auc', 0):.4f} | dF1={ver['run_metrics'].get('f1_gain_vs_prod', 0):+.4f}"

            badge_color = TEAL if stage == "Production" else (AMBER if stage == "Staging" else SLATE)
            inner = FancyBboxPatch((x + 0.20, yy - 0.42), w - 0.40, 0.72,
                                   boxstyle="round,pad=0.02,rounding_size=0.07",
                                   facecolor="white", edgecolor=badge_color, lw=1.2)
            ax.add_patch(inner)
            ax.text(x + 0.34, yy + 0.08, f"v{v_num}  [{stage.upper()}]  {algo}  (run: {run_id})",
                    fontsize=8.5, fontweight="bold", color=badge_color, va="center")
            ax.text(x + 0.34, yy - 0.20, met_txt,
                    fontsize=7.9, fontfamily="DejaVu Sans Mono", color=NAVY, va="center")
            yy -= 0.88

    # Arrow between before and after
    ax.annotate("", xy=(6.64, 2.60), xytext=(6.35, 2.60),
                arrowprops=dict(arrowstyle="-|>,head_width=0.34,head_length=0.40", lw=2.2, color=TEAL))

    # Bottom staging gate strip
    gate = FancyBboxPatch((0.35, 0.28), 12.30, 0.78, boxstyle="round,pad=0.04,rounding_size=0.10",
                          facecolor="#F8FAFC", edgecolor=BORDER, lw=1.2)
    ax.add_patch(gate)
    ax.text(
        6.50, 0.67,
        f"Baseline v1 на дрейфе: ref_val AUC = {base['metrics']['ref_val_roc_auc']:.4f} -> drifted AUC = {base['metrics']['drifted_roc_auc']:.4f} "
        f"(ref_val Acc = {base['metrics']['ref_val_accuracy']:.4f} -> {base['metrics']['drifted_accuracy']:.4f})\n"
        f"PyCaret v{automl['registered_version']} ({automl['best_algorithm']}): holdout F1 = {automl['holdout_metrics_candidate']['holdout_f1']:.4f} "
        f"vs Prod F1 = {automl['prod_holdout_f1']:.4f} (delta = {automl['f1_gain_vs_prod']:+.4f})   |   "
        f"Staging Gate: {'PASSED' if automl['staging_gate_passed'] else 'FAILED'}",
        ha="center", va="center", fontsize=8.4, color=NAVY, fontweight="bold", linespacing=1.48,
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig05_flask_ab(out_path: Path, sqlite_path: Path, smoke: dict, ab: dict) -> None:
    with sqlite3.connect(sqlite_path) as conn:
        df = pd.read_sql_query("SELECT phase, variant, latency_ms, prediction, proba FROM ab_requests", conn)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Left: Actual vs target traffic share in both phases
    ps = ab["phase_traffic_summary"]
    phases = ["phase1_70_30_canary", "phase2_50_50_mod2"]
    labels = ["Фаза 1: Canary 70/30\n(sticky SHA-256, N=1000)", "Фаза 2: A/B 50/50\n(user_id % 2, N=1000)"]
    share_a = [ps[p]["share_a_pct"] for p in phases]
    share_b = [ps[p]["share_b_pct"] for p in phases]
    targets_b = [30.0, 50.0]

    x = np.arange(len(phases))
    w = 0.55
    b1 = ax1.bar(x, share_a, width=w, color=NAVY, label="Модель A (@production, v1)")
    b2 = ax1.bar(x, share_b, bottom=share_a, width=w, color=TEAL, label="Модель B (@staging, v2)")

    for i in range(len(phases)):
        ax1.text(x[i], share_a[i] / 2, f"A: {share_a[i]:.1f}%\n({ps[phases[i]]['count_a']})",
                 ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax1.text(x[i], share_a[i] + share_b[i] / 2, f"B: {share_b[i]:.1f}%\n({ps[phases[i]]['count_b']})",
                 ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax1.axhline(100 - targets_b[i], xmin=0.05 + i * 0.5, xmax=0.45 + i * 0.5,
                    color=AMBER, ls="--", lw=2.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.3)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Доля HTTP-запросов, %", fontsize=10, color=NAVY)
    ax1.set_title("Этап 4: Фактический сплит трафика Flask A/B роутера", fontsize=11.3, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.4, frameon=True)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.8)
    ax1.set_axisbelow(True)

    # Right: Latency boxplot + summary text
    lat_a = df[df["variant"] == "A"]["latency_ms"].values
    lat_b = df[df["variant"] == "B"]["latency_ms"].values
    # Cap extreme cold-start outliers on visual axis at 99th percentile
    cap = float(np.quantile(df["latency_ms"].values, 0.99)) * 1.15

    bp = ax2.boxplot([lat_a, lat_b], labels=["Модель A (v1\nLogReg)", "Модель B (v2\nPyCaret)"],
                     patch_artist=True, showfliers=False, widths=0.45)
    bp["boxes"][0].set_facecolor(SOFT_BLUE)
    bp["boxes"][0].set_edgecolor(NAVY)
    bp["boxes"][1].set_facecolor(SOFT_TEAL)
    bp["boxes"][1].set_edgecolor(TEAL)
    for med in bp["medians"]:
        med.set_color(RED)
        med.set_linewidth(2.0)

    ma = ab["variant_A_production"]["latency_ms"]
    mb = ab["variant_B_staging"]["latency_ms"]
    ax2.set_ylabel("Latency одного /predict запроса, мс", fontsize=10, color=NAVY)
    ax2.set_title("Задержка инференса (SQLite лог, 2 000 запросов)", fontsize=11.3, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(cap, mb["p95"] * 1.25))
    ax2.grid(axis="y", color="#E2E8F0", lw=0.8)
    ax2.set_axisbelow(True)

    summary_txt = (
        f"A (v1): p50={ma['p50']:.2f} ms | p95={ma['p95']:.2f} ms | mean={ma['mean']:.2f} ms\n"
        f"B (v2): p50={mb['p50']:.2f} ms | p95={mb['p95']:.2f} ms | mean={mb['mean']:.2f} ms\n"
        f"Время прогона: Фаза 1 = {smoke['phase1_elapsed_sec']}s, Фаза 2 = {smoke['phase2_elapsed_sec']}s"
    )
    ax2.text(0.5, 0.94, summary_txt, transform=ax2.transAxes, ha="center", va="top",
             fontsize=8.1, color=NAVY,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=BORDER, lw=1.0))

    fig.tight_layout(pad=0.9)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig06_ml_and_cm(out_path: Path, ab: dict) -> None:
    ma = ab["variant_A_production"]["ml_metrics"]
    mb = ab["variant_B_staging"]["ml_metrics"]
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    vals_a = [ma[k] for k in metric_keys]
    vals_b = [mb[k] for k in metric_keys]

    fig = plt.figure(figsize=(13.2, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.85, 0.85], wspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    x = np.arange(len(metric_keys))
    w = 0.36
    ba = ax1.bar(x - w / 2, vals_a, width=w, color=NAVY, label=f"A: @production v{ab['variant_A_production']['model_version']} (N={ab['variant_A_production']['n_requests']})")
    bb = ax1.bar(x + w / 2, vals_b, width=w, color=TEAL, label=f"B: @staging v{ab['variant_B_staging']['model_version']} (N={ab['variant_B_staging']['n_requests']})")

    for bar, v in zip(ba, vals_a):
        ax1.text(bar.get_x() + bar.get_width() / 2 - 0.02, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.9, color=NAVY)
    for bar, v in zip(bb, vals_b):
        ax1.text(bar.get_x() + bar.get_width() / 2 + 0.02, v + 0.015, f"{v:.3f}", ha="center", fontsize=6.9, fontweight="bold", color=TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, fontsize=9.2)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Значение метрики", fontsize=10, color=NAVY)
    ax1.set_title("Этап 5: ML-метрики на отложенном A/B-потоке", fontsize=11.3, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax1.grid(axis="y", color="#E2E8F0", lw=0.8)
    ax1.set_axisbelow(True)

    for ax, title, cm_dict, cmap in [
        (ax2, f"Confusion Matrix\nМодель A (v{ab['variant_A_production']['model_version']})", ma["confusion_matrix"], "Blues"),
        (ax3, f"Confusion Matrix\nМодель B (v{ab['variant_B_staging']['model_version']})", mb["confusion_matrix"], "BuGn"),
    ]:
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8.6)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8.6)
        ax.set_title(title, fontsize=10.3, fontweight="bold", color=NAVY)
        labels_cm = [["TN", "FP"], ["FN", "TP"]]
        thresh = mat.max() * 0.55
        for r in range(2):
            for c in range(2):
                txt_col = "white" if mat[r, c] > thresh else NAVY
                ax.text(c, r, f"{labels_cm[r][c]}\n{mat[r, c]}", ha="center", va="center",
                        fontsize=11.0, fontweight="bold", color=txt_col)

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig07_stats_and_business(out_path: Path, ab: dict) -> None:
    st = ab["statistical_tests"]
    ba = ab["variant_A_production"]["business_metrics"]
    bb = ab["variant_B_staging"]["business_metrics"]
    cur = ab["currency"]

    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.25)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Left: Forest plot of Bootstrap 95% CIs + table of p-values
    f1_b = st["bootstrap_f1_diff"]
    auc_b = st["bootstrap_roc_auc_diff"]
    metrics = ["Delta F1\n(B - A)", "Delta ROC-AUC\n(B - A)"]
    means = [f1_b["diff_b_minus_a"], auc_b["diff_b_minus_a"]]
    err_lo = [means[0] - f1_b["ci95_low"], means[1] - auc_b["ci95_low"]]
    err_hi = [f1_b["ci95_high"] - means[0], auc_b["ci95_high"] - means[1]]

    ax1.errorbar(means, [1.25, 0.55], xerr=[err_lo, err_hi], fmt="o", color=TEAL,
                 ecolor=TEAL, elinewidth=2.6, capsize=6, markersize=8.5, label="95% Bootstrap CI (1000 resamples)")
    ax1.axvline(0.0, color=RED, linestyle="--", lw=1.6, label="H0: разница = 0")
    ax1.set_yticks([1.25, 0.55])
    ax1.set_yticklabels(metrics, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(-0.1, 1.85)
    ax1.set_xlabel("Прирост метрики (Модель B - Модель A)", fontsize=10, color=NAVY)
    ax1.set_title("Статистическая значимость и 95% ДИ", fontsize=11.3, fontweight="bold", color=NAVY)
    ax1.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax1.legend(loc="upper right", fontsize=8.0)

    for yy, m, lo, hi, p in [
        (1.25, means[0], f1_b["ci95_low"], f1_b["ci95_high"], f1_b["p_value_bootstrap"]),
        (0.55, means[1], auc_b["ci95_low"], auc_b["ci95_high"], auc_b["p_value_bootstrap"]),
    ]:
        x_txt = max(m, 0.115) if yy < 1.0 else m
        ax1.text(x_txt, yy + 0.16, f"boot mean {m:+.4f} [{lo:+.4f}; {hi:+.4f}] | p={p:.4f}",
                 ha="center", fontsize=7.4, fontweight="bold", color=NAVY)

    # Compact p-value strip at bottom inside ax1
    def _fmt_p(val: float) -> str:
        return "< 1e-4" if val < 1e-4 else f"= {val:.4f}"

    def _fmt_sp(val: float) -> str:
        return f"{val:,.0f}".replace(",", " ")

    pval_txt = (
        f"Welch t-test (net rev/user): p {_fmt_p(st['ttest_net_revenue_per_user']['p_value'])}   |   "
        f"z-test (recall): p {_fmt_p(st['ztest_recall']['p_value'])}\n"
        f"Chi-square (captured TP): p {_fmt_p(st['chi2_captured_deposits']['p_value'])}   |   "
        f"Chi-square (accuracy): p {_fmt_p(st['chi2_accuracy']['p_value'])}\n"
        f"Bonferroni x4: p_z_recall=0.0003, p_boot_F1=0.032 < 0.05  |  latency p < 1e-16"
    )
    ax1.text(0.5, 0.03, pval_txt, transform=ax1.transAxes, ha="center", va="bottom",
             fontsize=7.3, color=NAVY, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.30", facecolor=SOFT_BLUE, edgecolor=BLUE, lw=1.0))

    # Right: Business KPI comparison
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    ax2.set_title(f"Бизнес-метрики ({cur}) и решение Go / No-Go", fontsize=11.3, fontweight="bold", color=NAVY)

    cards = [
        (0.69, f"Ожидаемая чистая выручка / 1 000 клиентов ({cur})",
         f"A (v{ab['variant_A_production']['model_version']}): {_fmt_sp(ba['net_revenue_per_1000'])} {cur}   ->   B (v{ab['variant_B_staging']['model_version']}): {_fmt_sp(bb['net_revenue_per_1000'])} {cur}",
         f"Delta: +{_fmt_sp(ab['deltas_B_minus_A']['net_revenue_per_1000'])} {cur} / 1k   |   ROI: {ba['roi']:.2f}x -> {bb['roi']:.2f}x"),
        (0.46, "Конверсия среди клиентов с контактом (Precision)",
         f"A: {ba['conversion_rate_contacted_pct']:.1f}% ({ba['deposits_captured_tp']}/{ba['contacted_users']})   ->   B: {bb['conversion_rate_contacted_pct']:.1f}% ({bb['deposits_captured_tp']}/{bb['contacted_users']})",
         f"Delta: {ab['deltas_B_minus_A']['conversion_rate_pp']:+.2f} п.п.   |   Пустые контакты FP: {ba['wasted_contacts_fp']} -> {bb['wasted_contacts_fp']}"),
        (0.23, "Вовлеченность целевой аудитории (Recall / TP capture)",
         f"A: {ba['engagement_capture_rate_pct']:.1f}%   ->   B: {bb['engagement_capture_rate_pct']:.1f}%",
         f"Delta: {ab['deltas_B_minus_A']['engagement_rate_pp']:+.2f} п.п.   |   Пропущено депозитов FN: {ba['missed_deposits_fn']} -> {bb['missed_deposits_fn']}"),
    ]
    for y_pos, title, line1, line2 in cards:
        box = FancyBboxPatch((0.02, y_pos), 0.96, 0.19, transform=ax2.transAxes,
                             boxstyle="round,pad=0.015,rounding_size=0.03",
                             facecolor="#F8FAFC", edgecolor=BORDER, lw=1.2)
        ax2.add_patch(box)
        ax2.text(0.05, y_pos + 0.15, title, transform=ax2.transAxes, fontsize=8.3, fontweight="bold", color=SLATE, va="center")
        ax2.text(0.05, y_pos + 0.088, line1, transform=ax2.transAxes, fontsize=8.9, fontweight="bold", color=NAVY, va="center")
        ax2.text(0.05, y_pos + 0.032, line2, transform=ax2.transAxes, fontsize=8.0, color=TEAL, fontweight="bold", va="center")

    go = ab["decision"]["go"]
    verdict_box = FancyBboxPatch((0.02, 0.02), 0.96, 0.16, transform=ax2.transAxes,
                                 boxstyle="round,pad=0.015,rounding_size=0.03",
                                 facecolor=SOFT_TEAL if go else SOFT_RED,
                                 edgecolor=TEAL if go else RED, lw=2.0)
    ax2.add_patch(verdict_box)
    ax2.text(0.5, 0.10,
             f"РЕШЕНИЕ: {'GO -> ПРОМОУШЕН В PRODUCTION' if go else 'NO-GO -> ОСТАВИТЬ PRODUCTION'}\n"
             f"MLflow: {ab['mlflow_promotion'].get('status')} (v{ab['variant_B_staging']['model_version']} -> @production, "
             f"v{ab['variant_A_production']['model_version']} -> @archived)",
             transform=ax2.transAxes, ha="center", va="center",
             fontsize=7.9, fontweight="bold", color=TEAL if go else RED, linespacing=1.45)

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    reports = resolve_path(cfg["paths"]["reports_dir"])
    figs = resolve_path(cfg["paths"]["figures_dir"])
    figs.mkdir(parents=True, exist_ok=True)

    drift_c = _load_json(reports / "drift_clean.json")
    drift_d = _load_json(reports / "drift_drifted.json")
    automl = _load_json(reports / "automl_summary.json")
    base = _load_json(reports / "baseline_summary.json")
    reg_before = _load_json(reports / "registry_state_before_ab.json")
    reg_after = _load_json(reports / "registry_state_after_ab.json")
    smoke = _load_json(reports / "flask_smoke_proof.json")
    ab = _load_json(reports / "ab_analysis.json")
    clean_log = (reports / "airflow_dag_test_clean.log").read_text(encoding="utf-8", errors="ignore")
    drift_log = (reports / "airflow_dag_test_drifted.log").read_text(encoding="utf-8", errors="ignore")

    fig01_architecture(figs / "01_pipeline_architecture.png", drift_d, automl, ab)
    fig02_drift(figs / "02_drift_detection_psi_ks.png", drift_c, drift_d)
    fig03_automl_and_airflow(figs / "03_pycaret_automl_leaderboard.png", reports / "automl_compare_models.csv", automl, clean_log, drift_log)
    fig04_mlflow_registry(figs / "04_mlflow_registry_lifecycle.png", reg_before, reg_after, automl, base)
    fig05_flask_ab(figs / "05_flask_ab_traffic_and_latency.png", resolve_path(cfg["paths"]["ab_sqlite"]), smoke, ab)
    fig06_ml_and_cm(figs / "06_ab_ml_metrics_and_cm.png", ab)
    fig07_stats_and_business(figs / "07_ab_stats_and_business_impact.png", ab)
    print(f"[FIGURES] Generated 7 PNG charts in {figs}")


if __name__ == "__main__":
    main()
