"""End-to-end local runner (without Airflow daemon) for fast reproduction checks."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from src.analyze_ab import analyze_ab_logs
from src.automl_retrain import run_automl_and_register
from src.config import PROJECT_ROOT, load_config
from src.data import prepare_datasets
from src.drift import run_drift_cli
from src.simulate_traffic import run_traffic_simulation
from src.train_baseline import train_and_register_baseline


def _wait_http(url: str, timeout_s: int = 40) -> None:
    import requests

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(f"Service did not become ready: {url}")


def main() -> None:
    cfg = load_config()
    py = sys.executable
    mlflow_port = "5050"
    flask_port = str(cfg["ab_test"]["router_port"])

    prepare_datasets(cfg=cfg, force=False)
    run_drift_cli("data/train_ref.csv", "data/current_clean.csv", "reports/drift_clean.json", label="clean")
    run_drift_cli("data/train_ref.csv", "data/current_drifted.csv", "reports/drift_drifted.json", label="drifted")

    mlflow_proc = subprocess.Popen(
        [
            py,
            "-m",
            "mlflow",
            "server",
            "--host",
            "127.0.0.1",
            "--port",
            mlflow_port,
            "--backend-store-uri",
            f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}",
            "--default-artifact-root",
            str(PROJECT_ROOT / "mlruns"),
        ],
        cwd=str(PROJECT_ROOT),
    )
    flask_proc = None
    try:
        _wait_http(f"http://127.0.0.1:{mlflow_port}/health", timeout_s=45)
        train_and_register_baseline()
        run_automl_and_register()

        flask_proc = subprocess.Popen([py, "-m", "src.app"], cwd=str(PROJECT_ROOT))
        _wait_http(f"http://127.0.0.1:{flask_port}/health", timeout_s=45)
        run_traffic_simulation(base_url=f"http://127.0.0.1:{flask_port}", reset_first=True)
        analyze_ab_logs(auto_promote=True)
    finally:
        if flask_proc is not None:
            flask_proc.terminate()
            flask_proc.wait(timeout=10)
        mlflow_proc.terminate()
        mlflow_proc.wait(timeout=10)


if __name__ == "__main__":
    main()
