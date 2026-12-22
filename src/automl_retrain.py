"""Stage 2 & 3: PyCaret AutoML retraining with MLflow experiment logging and Registry transition to Staging."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from pycaret.classification import compare_models, finalize_model, pull, save_model, setup, tune_model
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_path
from src.registry import export_registry_snapshot, get_client, register_run_model


def _get_current_production_f1(client, model_name: str, val_df: pd.DataFrame, target_col: str) -> tuple[str | None, float]:
    """Evaluate current @production model on the new validation holdout for Staging gate."""
    try:
        prod_mv = client.get_model_version_by_alias(model_name, "production")
    except MlflowException:
        return None, 0.0

    prod_model = mlflow.sklearn.load_model(f"models:/{model_name}@production")
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col].astype(int)
    preds = prod_model.predict(X_val)
    return str(prod_mv.version), float(f1_score(y_val, preds, zero_division=0))


def run_automl_and_register(
    current_data_path: str | Path = "data/current_drifted.csv",
    train_ref_path: str | Path = "data/train_ref.csv",
) -> dict[str, Any]:
    """Execute PyCaret AutoML (setup -> compare_models -> tune_model -> finalize_model -> save_model)
    with log_experiment=True, verify improvement vs current Production on holdout, and register in Staging.
    """
    cfg = load_config()
    tracking_uri = cfg["mlflow_tracking_uri"]
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)

    automl_cfg = cfg["automl"]
    target_col = cfg["project"]["target_col"]
    exp_name = automl_cfg["mlflow_experiment_name"]
    model_name = automl_cfg["registered_model_name"]

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    cur_df = pd.read_csv(resolve_path(current_data_path))
    # Hold out 20% strictly for Staging promotion gate vs current Production model
    train_df, holdout_df = train_test_split(
        cur_df,
        test_size=0.20,
        stratify=cur_df[target_col],
        random_state=int(cfg["project"]["random_state"]),
    )
    train_df = train_df.reset_index(drop=True)
    holdout_df = holdout_df.reset_index(drop=True)

    # Ensure no lingering MLflow run conflicts with PyCaret internal tracking
    if mlflow.active_run() is not None:
        mlflow.end_run()

    # Stage 2: PyCaret AutoML with automatic MLflow logging
    setup(
        data=train_df,
        target=target_col,
        session_id=int(automl_cfg["session_id"]),
        fold=int(automl_cfg["cv_folds"]),
        normalize=True,
        fix_imbalance=False,
        log_experiment="mlflow",
        experiment_name=exp_name,
        experiment_custom_tags={"stage": "stage2_automl_retrain", "dataset": "bank_marketing_shifted"},
        verbose=False,
        html=False,
        memory=False,
    )

    include_models = list(automl_cfg.get("include_models", []))
    sort_metric = str(automl_cfg.get("sort_metric", "F1"))

    best_raw = compare_models(
        include=include_models if include_models else None,
        sort=sort_metric,
        n_select=1,
        verbose=False,
    )
    leaderboard = pull().copy()
    leaderboard_path = reports_dir / "automl_compare_models.csv"
    leaderboard.to_csv(leaderboard_path, index=True)

    # Tune top model for the target metric (F1)
    best_tuned = tune_model(best_raw, optimize=sort_metric, n_iter=12, choose_better=True, verbose=False)
    tuned_cv = pull().copy()
    final_model = finalize_model(best_tuned)

    # Save PyCaret pipeline artifact locally
    pycaret_save_stem = str(models_dir / "pycaret_best_model")
    save_model(final_model, pycaret_save_stem, verbose=False)
    joblib.dump(final_model, models_dir / "candidate_model_b.joblib")

    # End PyCaret's active MLflow run cleanly before logging the clean Serving/Registry candidate run
    if mlflow.active_run() is not None:
        mlflow.end_run()

    # Evaluate final PyCaret pipeline vs current Production Model A on clean holdout
    X_ho = holdout_df.drop(columns=[target_col])
    y_ho = holdout_df[target_col].astype(int)
    b_pred = final_model.predict(X_ho)
    b_proba = final_model.predict_proba(X_ho)[:, 1]

    cand_metrics = {
        "holdout_accuracy": round(float(accuracy_score(y_ho, b_pred)), 5),
        "holdout_precision": round(float(precision_score(y_ho, b_pred, zero_division=0)), 5),
        "holdout_recall": round(float(recall_score(y_ho, b_pred, zero_division=0)), 5),
        "holdout_f1": round(float(f1_score(y_ho, b_pred, zero_division=0)), 5),
        "holdout_roc_auc": round(float(roc_auc_score(y_ho, b_proba)), 5),
    }

    client = get_client(tracking_uri)
    prod_version, prod_holdout_f1 = _get_current_production_f1(client, model_name, holdout_df, target_col)
    f1_gain = cand_metrics["holdout_f1"] - prod_holdout_f1
    min_gain = float(automl_cfg.get("min_f1_improvement", 0.01))
    passes_staging_gate = bool(prod_version is None or f1_gain >= min_gain)

    best_algo = type(best_tuned.steps[-1][1]).__name__ if hasattr(best_tuned, "steps") else type(best_tuned).__name__
    cv_mean_row = tuned_cv.loc["Mean"].to_dict() if "Mean" in tuned_cv.index else {}

    # Log the finalized PyCaret pipeline as a clean sklearn artifact for fast Flask/MLflow loading
    mlflow.set_experiment(exp_name)
    with mlflow.start_run(run_name=f"candidate_staging_{best_algo}") as run:
        mlflow.log_params(
            {
                "model_family": best_algo,
                "role": "candidate_staging_B",
                "train_regime": "shifted_wave_pycaret_automl",
                "train_rows": len(train_df),
                "cv_folds": int(automl_cfg["cv_folds"]),
                "sort_metric": sort_metric,
                "models_compared": len(leaderboard),
                "pycaret_version": __import__("pycaret").__version__,
            }
        )
        # Log top hyperparams of final estimator
        est = final_model.steps[-1][1] if hasattr(final_model, "steps") else final_model
        for pk, pv in list(est.get_params().items())[:25]:
            if pv is None or isinstance(pv, (int, float, str, bool)):
                mlflow.log_param(f"est_{pk}", pv)

        mlflow.log_metrics(cand_metrics)
        mlflow.log_metric("prod_holdout_f1", round(prod_holdout_f1, 5))
        mlflow.log_metric("f1_gain_vs_prod", round(f1_gain, 5))
        mlflow.log_artifact(str(leaderboard_path), artifact_path="automl_reports")
        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            input_example=X_ho.iloc[:3],
        )
        candidate_run_id = run.info.run_id

    target_stage = "Staging" if passes_staging_gate else "None"
    new_version = register_run_model(
        client=client,
        model_name=model_name,
        run_id=candidate_run_id,
        artifact_subpath="model",
        stage=target_stage,
        description=(
            f"PyCaret AutoML candidate Model B ({best_algo}). "
            f"Holdout F1={cand_metrics['holdout_f1']:.4f} vs Production F1={prod_holdout_f1:.4f}."
        ),
        tags={
            "model_role": "B_candidate",
            "algorithm": best_algo,
            "holdout_f1": str(cand_metrics["holdout_f1"]),
            "holdout_roc_auc": str(cand_metrics["holdout_roc_auc"]),
            "staging_gate_passed": str(passes_staging_gate),
        },
    )

    summary = {
        "best_algorithm": best_algo,
        "leaderboard_rows": len(leaderboard),
        "top3_leaderboard": leaderboard.head(3).reset_index().to_dict(orient="records"),
        "tuned_cv_mean": {k: float(v) for k, v in cv_mean_row.items() if isinstance(v, (int, float))},
        "holdout_metrics_candidate": cand_metrics,
        "prod_version_compared": prod_version,
        "prod_holdout_f1": round(prod_holdout_f1, 5),
        "f1_gain_vs_prod": round(f1_gain, 5),
        "staging_gate_passed": passes_staging_gate,
        "registered_model_name": model_name,
        "registered_version": new_version,
        "assigned_stage": target_stage,
        "candidate_run_id": candidate_run_id,
        "pycaret_artifact": f"{cfg['paths']['models_dir']}/pycaret_best_model.pkl",
    }
    (reports_dir / "automl_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    export_registry_snapshot(client, model_name, reports_dir / "registry_state_before_ab.json")
    print(
        f"[AUTOML] Best={best_algo} | Holdout F1={cand_metrics['holdout_f1']:.4f} "
        f"(vs Prod v{prod_version} F1={prod_holdout_f1:.4f}, delta={f1_gain:+.4f}) "
        f"-> Registered v{new_version} [{target_stage}]"
    )
    return summary


if __name__ == "__main__":
    run_automl_and_register()
