from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from biod.utils.artifact_schema import (
    ArtifactSchemaError,
    artifact_filename,
    load_artifact,
    probabilities_from_logits,
    write_artifact,
)


def fuse_embeddings(
    embeddings: Sequence[np.ndarray],
    *,
    n_components: int,
    batch_size: int,
    random_state: int,
) -> np.ndarray:
    """Fuse FM embeddings by random projection and a Hadamard product (KrossFuse)."""
    if not embeddings:
        raise ArtifactSchemaError("at least one embedding matrix is required")
    if n_components <= 0:
        raise ArtifactSchemaError("n_components must be positive")
    if batch_size <= 0:
        raise ArtifactSchemaError("batch_size must be positive")

    sample_count = np.asarray(embeddings[0]).shape[0]
    rng = np.random.default_rng(random_state)
    feature_matrices: list[np.ndarray] = []
    projection_matrices: list[np.ndarray] = []

    for matrix_like in embeddings:
        matrix = np.asarray(matrix_like, dtype=np.float32)
        if matrix.ndim != 2:
            raise ArtifactSchemaError("each embedding input must be a 2D array")
        if matrix.shape[0] != sample_count:
            raise ArtifactSchemaError("embedding inputs must have the same sample count")

        projection = rng.uniform(
            low=-np.sqrt(3),
            high=np.sqrt(3),
            size=(matrix.shape[1], n_components),
        ).astype(np.float32) / np.sqrt(n_components)
        feature_matrices.append(matrix)
        projection_matrices.append(projection)

    fused = np.zeros((sample_count, n_components), dtype=np.float32)
    for start in range(0, sample_count, batch_size):
        end = min(start + batch_size, sample_count)
        batch_projected = [
            matrix[start:end] @ projection
            for matrix, projection in zip(feature_matrices, projection_matrices)
        ]
        fused[start:end] = np.prod(np.stack(batch_projected, axis=0), axis=0)

    return fused


def build_ensemble_artifact(
    artifacts: Sequence[Mapping[str, np.ndarray]],
    *,
    ensemble_name: str,
    task_type: str,
    seed: int,
    finetuned: bool | int,
    n_components: int,
    batch_size: int,
    random_state: int,
) -> dict[str, np.ndarray]:
    """Create an ensemble artifact payload from aligned FM artifacts."""
    if not artifacts:
        raise ArtifactSchemaError("at least one FM artifact is required")

    reference = artifacts[0]
    _validate_aligned_inputs(artifacts)

    logits = np.mean([np.asarray(artifact["logits"]) for artifact in artifacts], axis=0)
    embeddings = fuse_embeddings(
        [np.asarray(artifact["embeddings"]) for artifact in artifacts],
        n_components=n_components,
        batch_size=batch_size,
        random_state=random_state,
    )

    return {
        "sequence_ids": np.asarray(reference["sequence_ids"], dtype=str),
        "split": np.asarray(reference["split"]).item(),
        "labels": np.asarray(reference["labels"]),
        "logits": logits,
        "probabilities": probabilities_from_logits(logits, task_type),
        "embeddings": embeddings,
        "model_name": np.asarray(ensemble_name),
        "task_name": np.asarray(reference["task_name"]).item(),
        "seed": np.asarray(seed),
        "finetuned": np.asarray(bool(finetuned)),
    }


def run_ensemble_stage(cfg) -> list[Path]:
    """Read FM artifacts for each split and write paper ensemble artifacts."""
    output_paths: list[Path] = []
    prediction_root = Path(cfg.paths.fm_prediction_root)
    task_dir = prediction_root / cfg.task.dataset_sname

    for split in cfg.splits:
        artifacts = [
            load_artifact(task_dir / artifact_filename(fm_name, split, cfg.seed, cfg.finetuned))
            for fm_name in cfg.ensemble.fm_names
        ]
        ensemble = build_ensemble_artifact(
            artifacts,
            ensemble_name=cfg.ensemble.name,
            task_type=cfg.task.task_name,
            seed=cfg.seed,
            finetuned=cfg.finetuned,
            n_components=cfg.n_components,
            batch_size=cfg.batch_size,
            random_state=cfg.random_state,
        )
        output_path = task_dir / artifact_filename(
            cfg.ensemble.name,
            split,
            cfg.seed,
            cfg.finetuned,
        )
        if output_path.exists() and not cfg.overwrite:
            raise FileExistsError(f"ensemble artifact already exists: {output_path}")
        output_paths.append(
            write_artifact(
                output_path,
                sequence_ids=ensemble["sequence_ids"],
                split=str(ensemble["split"]),
                labels=ensemble["labels"],
                logits=ensemble["logits"],
                probabilities=ensemble["probabilities"],
                embeddings=ensemble["embeddings"],
                model_name=str(ensemble["model_name"]),
                task_name=str(ensemble["task_name"]),
                seed=int(ensemble["seed"]),
                finetuned=bool(ensemble["finetuned"]),
            )
        )

    return output_paths


def _validate_aligned_inputs(artifacts: Sequence[Mapping[str, np.ndarray]]) -> None:
    reference = artifacts[0]
    for artifact in artifacts[1:]:
        for key in ("sequence_ids", "labels"):
            if not np.array_equal(reference[key], artifact[key]):
                raise ArtifactSchemaError(f"FM artifacts have mismatched {key}")

        for key in ("split", "task_name"):
            if np.asarray(reference[key]).item() != np.asarray(artifact[key]).item():
                raise ArtifactSchemaError(f"FM artifacts have mismatched {key}")

        if np.asarray(reference["logits"]).shape != np.asarray(artifact["logits"]).shape:
            raise ArtifactSchemaError("FM artifacts have mismatched logit shapes")
