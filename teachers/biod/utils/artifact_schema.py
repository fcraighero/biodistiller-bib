from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REQUIRED_ARTIFACT_KEYS: tuple[str, ...] = (
    "sequence_ids",
    "split",
    "labels",
    "logits",
    "probabilities",
    "embeddings",
    "model_name",
    "task_name",
    "seed",
    "finetuned",
)

ARRAY_ARTIFACT_KEYS: tuple[str, ...] = (
    "sequence_ids",
    "labels",
    "logits",
    "probabilities",
    "embeddings",
)

SCALAR_ARTIFACT_KEYS: tuple[str, ...] = (
    "split",
    "model_name",
    "task_name",
    "seed",
    "finetuned",
)

REGRESSION_TASK_NAMES: frozenset[str] = frozenset({"APA", "MRL", "regression"})


class ArtifactSchemaError(ValueError):
    """Raised when a saved model artifact does not match the shared schema."""


def artifact_filename(
    model_name: str,
    split: str,
    seed: int,
    finetuned: bool | int,
) -> str:
    """Return the standard per-split artifact filename."""
    _validate_name_component("model_name", model_name)
    _validate_name_component("split", split)
    seed_value = _coerce_seed(seed)
    finetuned_value = _coerce_finetuned(finetuned)
    return f"{model_name}_{split}_{seed_value}_{int(finetuned_value)}.npz"


def probabilities_from_logits(logits: Any, task_name: str) -> np.ndarray:
    """Convert logits to probability-like outputs for artifact storage."""
    logits_array = np.asarray(logits)
    if logits_array.ndim == 1:
        logits_array = logits_array.reshape(-1, 1)

    if task_name == "multiclass":
        shifted_logits = logits_array - logits_array.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted_logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    if task_name in {"multilabel", "binary"}:
        return 1.0 / (1.0 + np.exp(-logits_array))

    return logits_array


def build_artifact(
    *,
    sequence_ids: Any,
    split: str,
    labels: Any,
    logits: Any,
    probabilities: Any,
    embeddings: Any,
    model_name: str,
    task_name: str,
    seed: int,
    finetuned: bool | int,
) -> dict[str, np.ndarray]:
    """Build and validate the shared FM/ensemble/student `.npz` payload."""
    labels_array = np.asarray(labels)
    if labels_array.dtype == object:
        labels_array = np.stack(labels_array)

    artifact = {
        "sequence_ids": np.asarray(sequence_ids, dtype=str),
        "split": np.asarray(split),
        "labels": labels_array,
        "logits": np.asarray(logits),
        "probabilities": np.asarray(probabilities),
        "embeddings": np.asarray(embeddings),
        "model_name": np.asarray(model_name),
        "task_name": np.asarray(task_name),
        "seed": np.asarray(_coerce_seed(seed)),
        "finetuned": np.asarray(_coerce_finetuned(finetuned)),
    }
    validate_artifact(artifact)
    return artifact


def write_artifact(
    path: str | PathLike[str],
    *,
    sequence_ids: Any,
    split: str,
    labels: Any,
    logits: Any,
    probabilities: Any,
    embeddings: Any,
    model_name: str,
    task_name: str,
    seed: int,
    finetuned: bool | int,
    compressed: bool = True,
) -> Path:
    """Write a validated artifact to `path` and return the resolved path."""
    output_path = Path(path)
    if output_path.suffix != ".npz":
        raise ArtifactSchemaError(f"artifact path must end in .npz: {output_path}")

    artifact = build_artifact(
        sequence_ids=sequence_ids,
        split=split,
        labels=labels,
        logits=logits,
        probabilities=probabilities,
        embeddings=embeddings,
        model_name=model_name,
        task_name=task_name,
        seed=seed,
        finetuned=finetuned,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save = np.savez_compressed if compressed else np.savez
    save(output_path, **artifact)
    return output_path


def load_artifact(path: str | PathLike[str]) -> dict[str, np.ndarray]:
    """Load a `.npz` artifact and validate it against the shared schema."""
    artifact_path = Path(path)
    with np.load(artifact_path, allow_pickle=False) as data:
        artifact = {key: data[key] for key in data.files}
    validate_artifact(artifact, source=artifact_path)
    return artifact


def validate_artifact(
    artifact: Mapping[str, Any],
    *,
    source: str | PathLike[str] | None = None,
) -> None:
    """Validate required keys, scalar metadata, shapes, and finite numeric data."""
    prefix = f"{source}: " if source is not None else ""
    missing_keys = sorted(set(REQUIRED_ARTIFACT_KEYS) - set(artifact))
    if missing_keys:
        raise ArtifactSchemaError(
            f"{prefix}artifact is missing required keys: {missing_keys}"
        )

    arrays = {key: np.asarray(artifact[key]) for key in ARRAY_ARTIFACT_KEYS}
    _validate_sample_arrays(arrays, prefix)
    _validate_scalar_metadata(artifact, prefix)

    if arrays["logits"].shape != arrays["probabilities"].shape:
        raise ArtifactSchemaError(
            f"{prefix}logits and probabilities must have identical shapes; "
            f"got {arrays['logits'].shape} and {arrays['probabilities'].shape}"
        )

    for key in ("logits", "probabilities", "embeddings"):
        if not np.all(np.isfinite(arrays[key])):
            raise ArtifactSchemaError(f"{prefix}{key} must contain only finite values")

    task_name = np.asarray(artifact["task_name"]).item()
    probabilities = arrays["probabilities"]
    if task_name not in REGRESSION_TASK_NAMES and np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ArtifactSchemaError(
            f"{prefix}classification probabilities must be in the inclusive range [0, 1]"
        )


def _validate_sample_arrays(
    arrays: Mapping[str, np.ndarray],
    prefix: str,
) -> None:
    if arrays["sequence_ids"].ndim != 1:
        raise ArtifactSchemaError(f"{prefix}sequence_ids must be a 1D array")

    sample_count = arrays["sequence_ids"].shape[0]
    for key, value in arrays.items():
        if value.ndim == 0:
            raise ArtifactSchemaError(f"{prefix}{key} must include a sample axis")
        if value.shape[0] != sample_count:
            raise ArtifactSchemaError(
                f"{prefix}{key} has {value.shape[0]} samples, expected {sample_count}"
            )

    for key in ("logits", "probabilities", "embeddings"):
        if arrays[key].ndim != 2:
            raise ArtifactSchemaError(f"{prefix}{key} must be a 2D array")


def _validate_scalar_metadata(artifact: Mapping[str, Any], prefix: str) -> None:
    for key in SCALAR_ARTIFACT_KEYS:
        value = np.asarray(artifact[key])
        if value.shape != ():
            raise ArtifactSchemaError(f"{prefix}{key} must be a scalar")

    for key in ("split", "model_name", "task_name"):
        value = np.asarray(artifact[key]).item()
        _validate_name_component(key, value)

    _coerce_seed(np.asarray(artifact["seed"]).item())
    _coerce_finetuned(np.asarray(artifact["finetuned"]).item())


def _validate_name_component(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ArtifactSchemaError(f"{name} must be a non-empty string")
    if "/" in value or "\\" in value:
        raise ArtifactSchemaError(f"{name} must not contain path separators")


def _coerce_seed(seed: Any) -> int:
    if isinstance(seed, (bool, np.bool_)):
        raise ArtifactSchemaError("seed must be an integer")
    if not isinstance(seed, (int, np.integer)):
        raise ArtifactSchemaError("seed must be an integer")
    return int(seed)


def _coerce_finetuned(finetuned: Any) -> bool:
    if isinstance(finetuned, (bool, np.bool_)):
        return bool(finetuned)
    if isinstance(finetuned, (int, np.integer)) and finetuned in (0, 1):
        return bool(finetuned)
    raise ArtifactSchemaError("finetuned must be a boolean or 0/1 integer")
