"""Normalised teacher ranks, computed from the run tables.

    For each task, take the 5-seed mean of the student's test metric for every teacher,
    rank the 7 teachers 1..7 (ties averaged), sum each teacher's ranks over the tasks,
    and divide by 7 * n_tasks.

Metric: test_MCC on the classification tasks, test_R2 on the regression tasks (APA, MRL).

    rank_4task  4 classification tasks, arm "KD" (logits KD alone)
                -> the entropy panels (Figure 2D, Figure S9), denominator 28
    rank_6task  all 6 tasks, arm "RKD-DA" (RKD-DA alone)
                -> the CKA panel (Figure 2B), denominator 42
"""
from __future__ import annotations

import pandas as pd

from biodistiller import paths

FMS = ["rnamsm", "utrlmteel", "rnafm", "ntv3",
       "EnsRNA", "EnsDNA", "EnsMM"]
TASKS_6 = ["ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL"]
TASKS_4 = ["ncRNA", "Enhancers", "OCR", "Subcell"]
REGRESSION = {"APA", "MRL"}

ARM_4TASK = "KD"   # logits KD alone
ARM_6TASK = "RKD-DA"    # RKD-DA alone

RUN_TABLES = {"cnn": "cnn.parquet", "explainn": "explainn.parquet"}


def load_run_table(student: str) -> pd.DataFrame:
    """Split each run configuration into teacher and loss."""
    path = paths.RESULTS / RUN_TABLES[student]
    df = pd.read_parquet(path)
    df[["fm", "arm"]] = df["configuration"].str.split(" ", n=1, expand=True)
    return df


def ranks(student: str, tasks: list[str], arm: str) -> pd.Series:
    """Normalised rank per teacher: summed per-task ranks over 7 * len(tasks)."""
    df = load_run_table(student)
    total = pd.Series(0.0, index=FMS)
    for task in tasks:
        metric = "test_R2" if task in REGRESSION else "test_MCC"
        cell = df[(df["task"] == task) & (df["arm"] == arm)]
        means = cell.groupby("fm")[metric].mean().reindex(FMS)
        if means.isna().any():
            missing = list(means[means.isna()].index)
            raise ValueError(f"{student}/{task}/{arm}: no runs for {missing}")
        total += means.rank(method="average")
    return total / (len(FMS) * len(tasks))


def rank_4task(student: str) -> pd.Series:
    """Entropy panels: 4 classification tasks, logits-KD arm."""
    return ranks(student, TASKS_4, ARM_4TASK)


def rank_6task(student: str) -> pd.Series:
    """CKA panel: all 6 tasks, RKD-DA arm."""
    return ranks(student, TASKS_6, ARM_6TASK)


def table() -> pd.DataFrame:
    """Both rank sets for both students, long form."""
    rows = []
    for student in RUN_TABLES:
        r4, r6 = rank_4task(student), rank_6task(student)
        rows += [dict(student=student, fm=fm, rank_4task=r4[fm], rank_6task=r6[fm])
                 for fm in FMS]
    return pd.DataFrame(rows)


def main() -> None:
    print(table().to_string(index=False))


if __name__ == "__main__":
    main()
