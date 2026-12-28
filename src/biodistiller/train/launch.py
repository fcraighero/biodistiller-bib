"""Launch a student by task, teacher, loss and seed.

    python -m biodistiller.train.launch --task ncRNA
    python -m biodistiller.train.launch --task MRL --teacher rnafm --loss RKDDA_KD
    python -m biodistiller.train.launch --student explainn --task Subcell --teacher EnsRNA \
        --loss KD --seed 1 --epochs 2 --dry-run

Teacher outputs and datasets must already be in place (README.md, "Training inputs").
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from biodistiller import paths

SEQUENCE_SETTINGS = {
    "cnn": {t: {"modality": "dna", "min_length": 100}
            for t in ("ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL")},
    "explainn": {"ncRNA":     {"modality": "rna", "min_length": 1022},
                 "Enhancers": {"modality": "dna", "min_length": 1022},
                 "OCR":       {"modality": "dna", "min_length": 1022},
                 "APA":       {"modality": "rna", "min_length": 1022},
                 "Subcell":   {"modality": "rna", "min_length": 1022},
                 "MRL":       {"modality": "rna", "min_length": 1022}},
}
MODEL_ARG = {"cnn": "baselinecnn", "explainn": "explainn"}

# The 7 paper losses, as the Hydra kdist configs each one switches on.
LOSSES = {"KD": ["kd"], "cosKD": ["coskd"], "cosKD_KD": ["coskd", "kd"],
          "RKDDA": ["rkd_da"], "RKDDA_KD": ["rkd_da", "kd"],
          "VkD": ["vkd"], "VkD_KD": ["vkd", "kd"]}

# The 7 teachers: four standalone foundation models and three fused ensembles.
TEACHERS = ["rnamsm", "utrlmteel", "rnafm", "ntv3",
            "EnsRNA", "EnsDNA", "EnsMM"]
SEEDS = [1, 2, 3, 4, 42]


def plan(student: str, task: str, teacher: str | None, loss: str | None,
         seed: int, epochs: int) -> tuple[list[str], str]:
    """The Hydra overrides for one run, and the name its output directory gets."""
    settings = SEQUENCE_SETTINGS[student][task]
    flags = [f"model={MODEL_ARG[student]}", f"task={task}", f"seed={seed}",
             f"task.min_length={settings['min_length']}", f"task.modality={settings['modality']}",
             f"trainer.max_epochs={epochs}"]
    if task == "APA":
        flags.append("task.label_name=label")
    arm = "baseline"
    if teacher:
        arm = f"{teacher}_{loss}"
        flags.append(f"kd.fm_names=[{teacher}_{seed}_1]")
        flags += [f"+kdist@kd.losses.{c}={c}" for c in LOSSES[loss]]
    return flags, f"{student}/{task}/{arm}_{seed}_{epochs}epochs"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", default="cnn", choices=list(SEQUENCE_SETTINGS))
    ap.add_argument("--task", required=True, choices=list(SEQUENCE_SETTINGS["explainn"]))
    ap.add_argument("--teacher", choices=TEACHERS, help="omit to train the baseline")
    ap.add_argument("--loss", choices=list(LOSSES), default="KD", help="with --teacher")
    ap.add_argument("--seed", type=int, default=42, choices=SEEDS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", type=Path, help="default: <outs>/trained/<student>/<task>/<arm>")
    ap.add_argument("--dry-run", action="store_true", help="print the command; run and write nothing")
    a = ap.parse_args()

    flags, name = plan(a.student, a.task, a.teacher, a.loss if a.teacher else None,
                       a.seed, a.epochs)
    out = a.out or paths.OUTS / "trained" / name
    cmd = [sys.executable, "-m", "biodistiller.train.runner", f"hydra.run.dir={out}", *flags]

    hf = paths.OUTS / "cache" / "hf" / a.student
    env = os.environ | {
        "BIOD_SPLIT_MANIFEST": str(paths.ROOT / "deposit" / "splits.json"),
        "BIOD_DATA_ROOT": str(paths.DATA_ROOT), "BIOD_FM_PREDICTION_ROOT": str(paths.FM_PREDS),
        "HF_HOME": str(hf), "HF_DATASETS_CACHE": str(hf / "datasets"),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    }
    print(" ".join(cmd), flush=True)
    if a.dry_run:
        return
    hf.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
