"""Teacher artifacts for student distillation.

The student reads embeddings and logits in dataset order from
{task}/{model}_{split}_{seed}_{finetuned}.npz for train, validation and test.
"""
from biodistiller.data.artifact_schema import (  # noqa: F401
    ARRAY_ARTIFACT_KEYS,
    REGRESSION_TASK_NAMES,
    REQUIRED_ARTIFACT_KEYS,
    SCALAR_ARTIFACT_KEYS,
    ArtifactSchemaError,
    artifact_filename,
    build_artifact,
    load_artifact,
    probabilities_from_logits,
    validate_artifact,
    write_artifact,
)
from biodistiller.data.datamodule import (  # noqa: F401
    load_teacher_artifact_array,
    teacher_artifact_path,
)

__all__ = [
    "ARRAY_ARTIFACT_KEYS",
    "REGRESSION_TASK_NAMES",
    "REQUIRED_ARTIFACT_KEYS",
    "SCALAR_ARTIFACT_KEYS",
    "ArtifactSchemaError",
    "artifact_filename",
    "build_artifact",
    "load_artifact",
    "probabilities_from_logits",
    "validate_artifact",
    "write_artifact",
    "load_teacher_artifact_array",
    "teacher_artifact_path",
]
