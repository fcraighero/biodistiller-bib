"""Resolve each student, task, arm and seed to a run and checkpoint."""
from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

from biodistiller.paths import RESULTS, ROOT, STUDENT_RUNS

TASKS = ["ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL"]
STUDENTS = {"cnn": "baselinecnn", "explainn": "ExplaiNN"}
SEEDS = [1, 2, 3, 4, 42]

BASELINE_PREFIX = "baseline"
DEFAULT_PREFIX = "EnsRNA_RKD-DA+KD"


def model_prefix(model: str) -> str:
    """Use the same configuration name for checkpoint directories and PWMs."""
    return model.replace(" ", "_")


@lru_cache(maxsize=None)
def best_kd_prefix() -> dict[tuple[str, str], str]:
    """The test-argmax arm per (student, task), as a PWM file prefix.

    Select the highest median test score over the five seeds for the motif
    comparison. Validation-selected arms use the mean validation score.
    """
    out = {}
    for student, key in STUDENTS.items():
        df = _bkv.load(key)
        for task in TASKS:
            kd = df[(df["Task"] == task) & (df["Model"] != "baseline")]
            pick = kd.groupby("Model")["test"].median().idxmax()
            out[(student, task)] = model_prefix(pick)
    return out

# ic_stratified.py uses the same labels without the "EnsRNA " prefix.
IC_ARMS = {
    "EnsRNA KD": "EnsRNA_KD",
    "EnsRNA VkD+KD": "EnsRNA_VkD+KD",
    "EnsRNA cosKD+KD": "EnsRNA_cosKD+KD",
}

FIG3_ARMS = ["Baseline", "EnsRNA RKD-DA+KD", "BestKD (test-argmax)", "BestKD (val-selected)"]
ALL_ARMS = FIG3_ARMS + list(IC_ARMS)

RUN_TABLE_FILES = {
    "explainn": "explainn.parquet",
    "cnn": "cnn.parquet",
}

from biodistiller.analysis import best_kd_val_table as _bkv


def mean_val_prefix() -> dict[tuple[str, str], str]:
    """Return the configuration with the best mean validation score."""
    out = {}
    for student, key in STUDENTS.items():
        for r in _bkv.rows_for(key):
            out[(student, r["Task"])] = model_prefix(r["Config_code"])
    return out


def val_selected_prefix(run_tables: Path) -> dict[tuple[str, str], str]:
    """mean_val_prefix() on the given run tables (best_kd_val_table reads its module STUDENTS)."""
    best_kd_prefix.cache_clear()
    _bkv.STUDENTS.clear()
    _bkv.STUDENTS.update({"baselinecnn": Path(run_tables) / RUN_TABLE_FILES["cnn"],
                          "ExplaiNN": Path(run_tables) / RUN_TABLE_FILES["explainn"]})
    return mean_val_prefix()


def arm_prefix(student: str, task: str, arm: str, val: dict | None = None) -> str:
    """The PWM-file prefix of one arm."""
    if arm == "Baseline":
        return BASELINE_PREFIX
    if arm == "EnsRNA RKD-DA+KD":
        return DEFAULT_PREFIX
    if arm == "BestKD (test-argmax)":
        return best_kd_prefix()[(student, task)]
    if arm == "BestKD (val-selected)":
        return val[(student, task)]
    if arm in IC_ARMS:
        return IC_ARMS[arm]
    raise SystemExit(f"unknown arm {arm!r}; known: {ALL_ARMS}")


def model_string(prefix: str) -> str:
    """Map a PWM prefix to the run table configuration."""
    return prefix.replace("_", " ")


def select_runs(student: str, task: str, model_filter: str, run_tables: Path,
                exact: bool = False) -> pd.DataFrame:
    """Rows of the run table for one student, task and configuration."""
    table = Path(run_tables) / RUN_TABLE_FILES[student]
    df = pd.read_parquet(table)
    col = df["configuration"]
    hit = (col == model_filter) if exact else col.str.contains(
        model_filter, na=False, regex=False)
    sel = df[(df["task"] == task) & hit]
    return sel[sel["student"] == student].sort_values("seed")


def resolve_run_dir(student: str, task: str, prefix: str, seed: int, outputs: Path) -> Path:
    directory = Path(outputs) / student / task / prefix / f"seed_{seed}"
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return directory


def find_ckpt(run_dir: Path) -> Path:
    """Return the checkpoint selected on validation data."""
    checkpoint = run_dir / "best.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def _anchor(p) -> Path:
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_roots(run_tables=None, outputs=None):
    """Resolve paths relative to the project root."""
    return (_anchor(run_tables or os.getenv("BIOD_RUN_TABLES") or RESULTS),
            _anchor(outputs or STUDENT_RUNS))


COLUMNS = ["student", "task", "arm", "prefix", "seed", "run_dir", "ckpt"]


def resolve(students, tasks, arms, seeds, run_tables: Path, outputs: Path | None = None,
            require_ckpt: bool = False) -> pd.DataFrame:
    val = val_selected_prefix(run_tables) if "BestKD (val-selected)" in arms else None
    rows = []
    for student in students:
        have_roots = outputs is not None and Path(outputs).is_dir()
        if require_ckpt and not have_roots:
            raise SystemExit(f"Student archive directory missing: {outputs}")
        for task in tasks:
            for arm in arms:
                prefix = arm_prefix(student, task, arm, val)
                sel = select_runs(student, task, model_string(prefix), run_tables, exact=True)
                for seed in seeds:
                    hit = sel[sel["seed"] == seed]
                    if len(hit) != 1:
                        raise SystemExit(f"expected 1 run-table row for {student} {task} {prefix!r} "
                                         f"(Model {model_string(prefix)!r}) seed {seed}, found {len(hit)}")
                    run_dir = ckpt = ""
                    if have_roots:
                        try:
                            d = resolve_run_dir(student, task, prefix, seed, outputs)
                        except FileNotFoundError as exc:
                            if require_ckpt:
                                raise SystemExit(str(exc)) from exc
                            print(f"warning: {exc}", file=sys.stderr)
                        else:
                            run_dir, ckpt = str(d), str(find_ckpt(d))
                    rows.append(dict(student=student, task=task, arm=arm, prefix=prefix, seed=seed,
                                     run_dir=run_dir, ckpt=ckpt))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("resolve", help="write run paths relative to the student archive root")
    r.add_argument("--student", required=True, help=f"{list(STUDENTS)} or all")
    r.add_argument("--task", required=True, help=f"{TASKS} or all")
    r.add_argument("--arm", action="append", help=f"repeatable; default {FIG3_ARMS}")
    r.add_argument("--seed", type=int, action="append", help=f"repeatable; default {SEEDS}")
    r.add_argument("--out", required=True)
    r.add_argument("--run-tables", default=None, help="dir with cnn.parquet, explainn.parquet")
    r.add_argument("--outputs", default=None)
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--tables-only", action="store_true", help="skip checkpoint discovery")
    mode.add_argument("--require-ckpt", action="store_true",
                   help="error unless every run resolves to a run dir and one checkpoint")
    a = ap.parse_args(argv)

    students = list(STUDENTS) if a.student == "all" else [a.student]
    tasks = TASKS if a.task == "all" else [a.task]
    for s in students:
        if s not in STUDENTS:
            raise SystemExit(f"unknown student {s!r}; known: {list(STUDENTS)}")
    for t in tasks:
        if t not in TASKS:
            raise SystemExit(f"unknown task {t!r}; known: {TASKS}")
    arms = a.arm or FIG3_ARMS
    for arm in arms:
        if arm not in ALL_ARMS:
            raise SystemExit(f"unknown arm {arm!r}; known: {ALL_ARMS}")
    seeds = a.seed or SEEDS

    rt, runs = load_roots(a.run_tables, a.outputs)
    df = resolve(students, tasks, arms, seeds, rt, None if a.tables_only else runs, a.require_ckpt)
    if a.tables_only:
        df = df.drop(columns=["run_dir", "ckpt"])
    else:
        for column in ("run_dir", "ckpt"):
            df[column] = df[column].map(lambda path: Path(path).relative_to(runs) if path else "")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, sep="\t", index=False)
    print(f"{len(df)} rows -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
