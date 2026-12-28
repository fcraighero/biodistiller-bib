"""Portable inputs and outputs for BIO-Distiller."""
from __future__ import annotations

import os
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOD_ROOT", "").strip() or SRC.parent.parent).expanduser().resolve()


def _env_path(var: str, default: Path) -> Path:
    """The path in `var`, or `default` if it is unset or blank. Relative paths start at ROOT."""
    raw = os.environ.get(var, "").strip()
    if not raw:
        return default
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


OUTS = _env_path("BIOD_OUTS", ROOT / "outs")

PWMS_OUT = OUTS / "pwms"            # pwm.extract -> <student>/<task>/<name>.npz
ANNOTATIONS = _env_path("BIOD_ANNOTATIONS", OUTS / "annotations")  # analysis.annotate_pwms -> Tomtom tables
TABLES = OUTS / "tables"            # derived CSVs
FIGURES = OUTS / "figures"          # PDF, SVG, PNG and their CSVs

OUT_DIRS = (PWMS_OUT, ANNOTATIONS, TABLES, FIGURES)

# Deposited inputs
FIGURE_INPUTS = _env_path("BIOD_FIGURE_INPUTS", ROOT / "data" / "figure_inputs")
DATA_ROOT = _env_path("BIOD_DATA_ROOT", ROOT / "data" / "datasets")
FM_PREDS = _env_path("BIOD_FM_PREDICTION_ROOT", ROOT / "data" / "teacher_outputs")
STUDENT_RUNS = _env_path("BIOD_STUDENT_RUNS", ROOT / "data" / "student_runs")

ANALYSIS = _env_path("BIOD_ANALYSIS", ROOT / "data" / "analysis")
RESULTS = ANALYSIS / "results"
# The PWM root the analyses read: the deposited matrices. Set BIOD_PWMS=outs/pwms to run them
# over matrices you extracted yourself.
PWMS = _env_path("BIOD_PWMS", ROOT / "data" / "pwms_acgt")
MEME = ANALYSIS / "meme"                       # the 4 Tomtom target databases
CKA = ANALYSIS / "cka"


def ensure_outs() -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def describe() -> str:
    """One block of text for the head of a log, so a run records its own layout."""
    return "\n".join([
        f"root   {ROOT}",
        f"outs   {OUTS}" + ("" if OUTS == ROOT / "outs" else "   [BIOD_OUTS]"),
        f"figure inputs {FIGURE_INPUTS}",
    ])


if __name__ == "__main__":
    print(describe())
