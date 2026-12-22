"""Stage 1: Apache Airflow DAG for daily data drift monitoring and conditional AutoML retraining.

Flow:
    prepare_or_validate_data
        -> detect_data_drift (PSI + KS-test + mean/median shift)
        -> branch_on_drift
            ├── [drift > threshold] -> run_pycaret_automl_and_register -> notify_staging_ready
            └── [no drift]          -> skip_retraining

Pass dag_run conf {"current_dataset": "data/current_clean.csv", "label": "clean"} to test the
no-drift branch without editing DAG code.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator

PROJECT_ROOT = Path(os.getenv("DZ5_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
ML_PYTHON = os.getenv("DZ5_ML_PYTHON", str(PROJECT_ROOT / ".venv" / "bin" / "python"))
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")


def _choose_retrain_branch(**context) -> str:
    """Read the JSON report produced by detect_data_drift and branch on PSI threshold."""
    dag_run = context.get("dag_run")
    conf = (dag_run.conf or {}) if dag_run else {}
    label = conf.get("label", "drifted")
    report_path = Path(conf.get("drift_report", PROJECT_ROOT / "reports" / f"drift_{label}.json"))

    data = json.loads(report_path.read_text(encoding="utf-8"))
    drift_detected = bool(data.get("drift_detected", False))
    max_psi = data.get("max_psi", 0.0)
    drifted_cols = data.get("drifted_features", [])
    print(
        f"[branch_on_drift] label={label} max_psi={max_psi} "
        f"drifted_features={drifted_cols} drift_detected={drift_detected}"
    )
    if drift_detected:
        return "run_pycaret_automl_and_register"
    return "skip_retraining"


default_args = {
    "owner": "mlops-student",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="drift_retrain_dag",
    description="Daily PSI/KS drift monitoring -> conditional PyCaret AutoML -> MLflow Registry Staging",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["bpmo", "dz5", "drift", "pycaret", "mlflow"],
) as dag:
    validate_data = BashOperator(
        task_id="validate_input_data",
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{ML_PYTHON} -c \"from src.data import prepare_datasets; "
            f"m = prepare_datasets(force=False); print('Dataset ready:', m['dataset'], m['total_rows'])\""
        ),
    )

    detect_data_drift = BashOperator(
        task_id="detect_data_drift",
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{ML_PYTHON} -m src.drift "
            "--reference data/train_ref.csv "
            "--current {{ dag_run.conf.get('current_dataset', 'data/current_drifted.csv') }} "
            "--output reports/drift_{{ dag_run.conf.get('label', 'drifted') }}.json "
            "--label {{ dag_run.conf.get('label', 'drifted') }}"
        ),
    )

    branch_on_drift = BranchPythonOperator(
        task_id="branch_on_drift",
        python_callable=_choose_retrain_branch,
    )

    run_automl = BashOperator(
        task_id="run_pycaret_automl_and_register",
        env={
            **os.environ,
            "MLFLOW_TRACKING_URI": MLFLOW_URI,
            "PYTHONPATH": str(PROJECT_ROOT),
        },
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{ML_PYTHON} -c \""
            "from src.automl_retrain import run_automl_and_register; "
            "run_automl_and_register(current_data_path='{{ dag_run.conf.get(\"current_dataset\", \"data/current_drifted.csv\") }}')"
            "\""
        ),
    )

    notify_staging = BashOperator(
        task_id="notify_staging_ready",
        bash_command=(
            f"cd {PROJECT_ROOT} && "
            f"{ML_PYTHON} -c \""
            "import json; d=json.load(open('reports/automl_summary.json')); "
            "print('STAGING READY:', d['registered_model_name'], 'v'+str(d['registered_version']), d['assigned_stage'])"
            "\""
        ),
    )

    skip_retraining = EmptyOperator(task_id="skip_retraining")

    validate_data >> detect_data_drift >> branch_on_drift
    branch_on_drift >> run_automl >> notify_staging
    branch_on_drift >> skip_retraining
