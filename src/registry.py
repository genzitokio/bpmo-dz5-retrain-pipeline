"""Stage 3: MLflow Model Registry helper API (versioning, aliases, stage tags, promotion)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import resolve_path


def get_client(tracking_uri: str) -> MlflowClient:
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri)


def ensure_registered_model(client: MlflowClient, model_name: str, description: str = "") -> None:
    try:
        client.get_registered_model(model_name)
    except MlflowException:
        client.create_registered_model(
            name=model_name,
            description=description or "Bank Marketing deposit propensity classifier (auto-retrain pipeline).",
        )


def set_stage_and_alias(
    client: MlflowClient,
    model_name: str,
    version: int | str,
    stage: str,
) -> None:
    """Assign MLflow 2.x alias (@production / @staging / @archived) AND lifecycle tag.

    In MLflow 2.9+, aliases are the modern replacement for deprecated stages, while
    transition_model_version_stage is kept safely as best-effort for classic UI visibility.
    """
    ver_str = str(version)
    alias = stage.strip().lower()
    if alias in {"production", "staging", "archived"}:
        client.set_registered_model_alias(model_name, alias, ver_str)
    client.set_model_version_tag(model_name, ver_str, "lifecycle_stage", stage)
    # Keep classic stage synchronized when supported by MLflow 2.x tracking server
    if stage in {"Staging", "Production", "Archived", "None"}:
        try:
            client.transition_model_version_stage(
                name=model_name,
                version=ver_str,
                stage=stage,
                archive_existing_versions=(stage == "Production"),
            )
        except Exception:
            pass


def register_run_model(
    client: MlflowClient,
    model_name: str,
    run_id: str,
    artifact_subpath: str = "model",
    stage: str = "Staging",
    description: str = "",
    tags: dict[str, str] | None = None,
) -> str:
    """Register a logged MLflow model artifact into Model Registry and set its stage/alias."""
    ensure_registered_model(client, model_name)
    model_uri = f"runs:/{run_id}/{artifact_subpath}"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    version = str(mv.version)

    if description:
        client.update_model_version(name=model_name, version=version, description=description)
    if tags:
        for k, v in tags.items():
            client.set_model_version_tag(model_name, version, k, str(v))

    set_stage_and_alias(client, model_name, version, stage)
    return version


def promote_staging_to_production(
    client: MlflowClient,
    model_name: str,
    new_version: str,
    ab_decision_summary: dict[str, Any],
) -> dict[str, Any]:
    """Promote candidate Staging version to Production and archive the previous Production version."""
    prev_prod = None
    try:
        prev_mv = client.get_model_version_by_alias(model_name, "production")
        prev_prod = str(prev_mv.version)
    except MlflowException:
        prev_prod = None

    if prev_prod and prev_prod != str(new_version):
        client.set_registered_model_alias(model_name, "archived", prev_prod)
        client.set_model_version_tag(model_name, prev_prod, "lifecycle_stage", "Archived")
        client.set_model_version_tag(model_name, prev_prod, "replaced_by_version", str(new_version))

    set_stage_and_alias(client, model_name, new_version, "Production")
    client.set_model_version_tag(model_name, str(new_version), "ab_test_status", "PROMOTED")
    client.set_model_version_tag(
        model_name, str(new_version), "ab_p_value", str(ab_decision_summary.get("p_value_f1_or_acc", ""))
    )

    # Remove staging alias after promotion if it points to the promoted version
    try:
        cur_staging = client.get_model_version_by_alias(model_name, "staging")
        if str(cur_staging.version) == str(new_version):
            client.delete_registered_model_alias(model_name, "staging")
    except MlflowException:
        pass

    return {
        "promoted_version": str(new_version),
        "archived_previous_version": prev_prod,
        "status": "PROMOTED",
    }


def export_registry_snapshot(
    client: MlflowClient,
    model_name: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Serialize current MLflow Registry aliases, versions, stages, metrics, and tags."""
    rm = client.get_registered_model(model_name)
    versions_info = []
    for mv in sorted(client.search_model_versions(f"name='{model_name}'"), key=lambda x: int(x.version)):
        run = client.get_run(mv.run_id)
        versions_info.append(
            {
                "name": mv.name,
                "version": str(mv.version),
                "run_id": mv.run_id,
                "current_stage": mv.current_stage,
                "status": mv.status,
                "description": mv.description or "",
                "tags": dict(mv.tags or {}),
                "run_metrics": {k: round(float(v), 5) for k, v in (run.data.metrics or {}).items()},
                "run_params": {k: str(v) for k, v in (run.data.params or {}).items()},
            }
        )

    snapshot = {
        "model_name": model_name,
        "aliases": dict(rm.aliases or {}),
        "versions": versions_info,
    }
    out = resolve_path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot
