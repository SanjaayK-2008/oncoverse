from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from ...core.exceptions import CheckpointError
from .files import json_safe, read_json, write_json_atomic
from .registry import ExportArtifact


DEPLOYMENT_METADATA_VERSION = 1
METADATA_FORMAT = "oncoverse.deployment"


def _parameter_count(model: Any) -> dict[str, int]:
    parameters = list(model.parameters())
    return {
        "total": int(sum(item.numel() for item in parameters)),
        "trainable": int(sum(item.numel() for item in parameters if item.requires_grad)),
        "state_tensors": int(len(model.state_dict())),
    }


def describe_preprocessing(preprocessor: Any, target_encoder: Any = None) -> dict[str, Any]:
    if preprocessor is None and target_encoder is None:
        return {"present": False, "bundled_in_artifact": False}
    metadata: dict[str, Any] = {"present": preprocessor is not None, "bundled_in_artifact": False}
    if preprocessor is not None:
        metadata["type"] = f"{type(preprocessor).__module__}.{type(preprocessor).__qualname__}"
        metadata["requirement"] = "Apply this preprocessor before feeding the exported tensor input."
        fields: dict[str, Any] = {}
        for name in (
            "feature_names_in_", "feature_names_out_", "n_features_in_", "n_features_out_",
            "mean_", "scale_", "var_", "categories_", "statistics_",
        ):
            try:
                value = getattr(preprocessor, name)
            except (AttributeError, TypeError, ValueError):
                continue
            fields[name] = json_safe(value)
        metadata["attributes"] = fields
    if target_encoder is not None:
        metadata["target_encoder"] = {
            "type": f"{type(target_encoder).__module__}.{type(target_encoder).__qualname__}",
            "classes": json_safe(getattr(target_encoder, "classes_", None)),
            "bundled_in_artifact": False,
        }
    return metadata


def build_deployment_metadata(
    *,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    checkpoint: dict[str, Any],
    checkpoint_validation: dict[str, Any],
    artifact: ExportArtifact,
    validation: dict[str, Any],
    benchmark: dict[str, Any] | None,
    quantization: dict[str, Any] | None,
    compatibility: dict[str, Any] | None,
    resources: dict[str, Any],
    passed: bool,
    limitations: list[str],
) -> dict[str, Any]:
    model = checkpoint["model"]
    config = dict(checkpoint.get("config") or {})
    model_config = dict(checkpoint.get("model_config") or {})
    if not config and hasattr(model, "get_config"):
        try:
            config = dict(model.get_config())
        except Exception:
            config = {}
    extra = checkpoint.get("extra") if isinstance(checkpoint.get("extra"), dict) else {}
    model_version = extra.get("model_version", extra.get("version", config.get("version", "unversioned")))
    feature_names = checkpoint.get("feature_names")
    class_names = checkpoint.get("class_names")
    if class_names is None:
        classes = getattr(model, "classes_", None)
        class_names = None if classes is None else list(classes)
    timestamp = datetime.now(timezone.utc).isoformat()
    export = artifact.as_dict()
    export["path"] = artifact.path.name
    export["published"] = passed
    return json_safe({
        "metadata_format": METADATA_FORMAT,
        "metadata_version": DEPLOYMENT_METADATA_VERSION,
        "deployment_id": str(uuid4()),
        "timestamp": timestamp,
        "created_at": timestamp,
        "model": {
            "name": model_config.get("model", config.get("name", type(model).__name__)),
            "class": f"{type(model).__module__}.{type(model).__qualname__}",
            "kind": checkpoint.get("model_kind"),
            "version": model_version,
            "source_checkpoint": str(checkpoint_path.resolve()),
            "source_checkpoint_sha256": checkpoint_sha256,
            "checkpoint_format_version": checkpoint.get("format_version"),
            "parameters": _parameter_count(model),
        },
        "config": config,
        "model_config": model_config,
        "feature_names": feature_names,
        "class_names": class_names,
        "preprocessing": describe_preprocessing(
            checkpoint.get("preprocessor"), checkpoint.get("target_encoder")
        ),
        "inputs": [item.as_dict() for item in artifact.inputs],
        "outputs": [item.as_dict() for item in artifact.outputs],
        "export": export,
        "runtime_requirements": artifact.runtime_requirements,
        "checkpoint_validation": checkpoint_validation,
        "validation": validation,
        "benchmark": benchmark,
        "resources": resources,
        "quantization": quantization or {"requested": None, "applied": False, "automatic": False},
        "compatibility": compatibility,
        "limitations": list(dict.fromkeys(limitations)),
        "validation_status": "passed" if passed else "failed",
        "deployment_claimed": False,
        "deployment_status": (
            "validation_failed_not_published" if not passed else
            "target_compatible_not_deployed" if compatibility and compatibility.get("compatible") else
            "validated_artifact_target_checks_failed" if compatibility else
            "validated_artifact_not_deployed"
        ),
    })


def validate_deployment_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise CheckpointError("deployment metadata must be a JSON object")
    if metadata.get("metadata_format") != METADATA_FORMAT:
        raise CheckpointError("not OncoVerse deployment metadata")
    if metadata.get("metadata_version") != DEPLOYMENT_METADATA_VERSION:
        raise CheckpointError(
            f"unsupported deployment metadata version {metadata.get('metadata_version')!r}; "
            f"expected {DEPLOYMENT_METADATA_VERSION}"
        )
    required = {
        "deployment_id", "timestamp", "model", "config", "feature_names", "class_names",
        "preprocessing", "inputs", "outputs", "export", "runtime_requirements", "validation",
        "benchmark", "resources", "limitations", "deployment_claimed",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise CheckpointError(f"deployment metadata is missing fields: {missing}")
    export = metadata.get("export")
    if not isinstance(export, dict) or not isinstance(export.get("format"), str):
        raise CheckpointError("deployment metadata export format is missing")
    for key in ("format_version", "path", "sha256", "size_bytes"):
        if export.get(key) in (None, ""):
            raise CheckpointError(f"deployment metadata export.{key} is missing")
    if not isinstance(metadata.get("inputs"), list) or not metadata["inputs"]:
        raise CheckpointError("deployment metadata inputs must be a non-empty list")
    if not isinstance(metadata.get("outputs"), list) or not metadata["outputs"]:
        raise CheckpointError("deployment metadata outputs must be a non-empty list")
    return metadata


def write_deployment_metadata(path: str | Path, metadata: dict[str, Any], *, overwrite: bool = False) -> Path:
    return write_json_atomic(path, validate_deployment_metadata(metadata), overwrite=overwrite)


def read_deployment_metadata(path: str | Path) -> dict[str, Any]:
    return validate_deployment_metadata(read_json(path))


def verify_deployment_artifact(metadata_path: str | Path) -> dict[str, Any]:
    """Verify a published artifact against its metadata without loading the model."""
    from .files import sha256_file

    metadata_file = Path(metadata_path).expanduser()
    metadata = read_deployment_metadata(metadata_file)
    metadata_file = metadata_file.resolve(strict=True)
    export = metadata.get("export") or {}
    relative = export.get("path")
    if not isinstance(relative, str) or not relative:
        raise CheckpointError("metadata does not identify an exported artifact")
    artifact_path = Path(relative).expanduser()
    if not artifact_path.is_absolute():
        artifact_path = metadata_file.parent / artifact_path
    artifact_path = artifact_path.resolve(strict=False)
    try:
        artifact_path.relative_to(metadata_file.parent)
    except ValueError as exc:
        raise CheckpointError("artifact path escapes the metadata directory") from exc
    if not artifact_path.is_file():
        raise CheckpointError(f"deployment artifact not found: {artifact_path}")
    digest = sha256_file(artifact_path)
    expected_digest = export.get("sha256")
    expected_size = export.get("size_bytes")
    passed = digest == expected_digest and artifact_path.stat().st_size == expected_size
    if not passed:
        raise CheckpointError("deployment artifact checksum or size does not match metadata")
    return {"passed": True, "artifact": str(artifact_path), "sha256": digest, "size_bytes": expected_size}


__all__ = [
    "DEPLOYMENT_METADATA_VERSION", "METADATA_FORMAT", "build_deployment_metadata",
    "describe_preprocessing", "read_deployment_metadata", "validate_deployment_metadata",
    "verify_deployment_artifact", "write_deployment_metadata",
]
