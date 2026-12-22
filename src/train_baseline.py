"""Train and register initial baseline Production model (Model A, v1) on reference data."""

from __future__ import annotations

import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_path
from src.data import CATEGORICAL_COLS, NUMERIC_COLS, prepare_datasets
from src.registry import export_registry_snapshot, get_client, register_run_model


def train_and_register_baseline() -> dict:
    cfg = load_config()
    prepare_datasets(cfg=cfg, force=False)

    data_dir = resolve_path(cfg["paths"]["data_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_ref = pd.read_csv(data_dir / "train_ref.csv")
    current_drifted = pd.read_csv(data_dir / "current_drifted.csv")
    target_col = cfg["project"]["target_col"]

    X = train_ref.drop(columns=[target_col])
    y = train_ref[target_col].astype(int)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=int(cfg["project"]["random_state"])
    )

    num_cols = [c for c in NUMERIC_COLS if c in X.columns]
    cat_cols = [c for c in CATEGORICAL_COLS if c in X.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    # Deliberately clean legacy baseline (unbalanced logistic regression on early campaign wave)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=int(cfg["project"]["random_state"]))),
        ]
    )
    pipeline.fit(X_tr, y_tr)

    val_pred = pipeline.predict(X_val)
    val_proba = pipeline.predict_proba(X_val)[:, 1]

    # Measure degradation on the drifted window before retraining
    X_drift = current_drifted.drop(columns=[target_col])
    y_drift = current_drifted[target_col].astype(int)
    drift_pred = pipeline.predict(X_drift)
    drift_proba = pipeline.predict_proba(X_drift)[:, 1]

    metrics = {
        "ref_val_accuracy": round(float(accuracy_score(y_val, val_pred)), 5),
        "ref_val_precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 5),
        "ref_val_recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 5),
        "ref_val_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 5),
        "ref_val_roc_auc": round(float(roc_auc_score(y_val, val_proba)), 5),
        "drifted_accuracy": round(float(accuracy_score(y_drift, drift_pred)), 5),
        "drifted_precision": round(float(precision_score(y_drift, drift_pred, zero_division=0)), 5),
        "drifted_recall": round(float(recall_score(y_drift, drift_pred, zero_division=0)), 5),
        "drifted_f1": round(float(f1_score(y_drift, drift_pred, zero_division=0)), 5),
        "drifted_roc_auc": round(float(roc_auc_score(y_drift, drift_proba)), 5),
    }

    local_path = models_dir / "baseline_model_a.joblib"
    joblib.dump(pipeline, local_path)

    client = get_client(cfg["mlflow_tracking_uri"])
    exp_name = cfg["automl"]["mlflow_experiment_name"]
    mlflow.set_experiment(exp_name)

    with mlflow.start_run(run_name="baseline_production_v1_logreg") as run:
        mlflow.log_params(
            {
                "model_family": "LogisticRegression",
                "role": "baseline_production_A",
                "train_regime": "early_wave_may_aug",
                "train_rows": len(X_tr),
                "C": 1.0,
                "class_weight": "None",
                "leakage_dropped": "duration",
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            input_example=X_val.iloc[:3],
        )
        run_id = run.info.run_id

    version = register_run_model(
        client=client,
        model_name=cfg["automl"]["registered_model_name"],
        run_id=run_id,
        artifact_subpath="model",
        stage="Production",
        description="Baseline Production Model A (LogisticRegression trained on early May-Aug wave).",
        tags={
            "model_role": "A_baseline",
            "algorithm": "LogisticRegression",
            "drifted_f1": str(metrics["drifted_f1"]),
            "drifted_roc_auc": str(metrics["drifted_roc_auc"]),
        },
    )

    summary = {
        "run_id": run_id,
        "registered_model_name": cfg["automl"]["registered_model_name"],
        "version": version,
        "stage": "Production",
        "metrics": metrics,
        "local_artifact": f"{cfg['paths']['models_dir']}/baseline_model_a.joblib",
    }
    (reports_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    export_registry_snapshot(client, cfg["automl"]["registered_model_name"], reports_dir / "registry_state_initial.json")
    print(f"[BASELINE] Registered {cfg['automl']['registered_model_name']} v{version} as Production | metrics={metrics}")
    return summary


if __name__ == "__main__":
    train_and_register_baseline()
