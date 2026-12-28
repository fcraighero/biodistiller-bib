"""Best distillation configuration per task, selected on validation.

For each student and task, select the teacher-loss pair with the highest mean validation
metric over the five seeds and report its test mean and standard deviation. The pair with the
highest mean test metric is reported alongside as an oracle upper bound.

The Model column identifies each teacher-loss pair. The metric is R2 for the
regression tasks and MCC for the rest.
"""
from __future__ import annotations

import pandas as pd

from biodistiller import paths

STUDENTS = {"baselinecnn": paths.RESULTS / "cnn.parquet",
            "ExplaiNN": paths.RESULTS / "explainn.parquet"}
TASKS = ["ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL"]
REGRESSION = {"APA", "MRL"}

TEACHERS = {
    "EnsRNA": "EnsRNA", "EnsDNA": "EnsDNA",
    "EnsMM": "EnsMM", "ntv3": "NT (v3)", "rnafm": "RNAFM",
    "rnamsm": "RNAMSM", "utrlmteel": "UTRLM (TE+EL)",
    "utrlmmrl": "UTRLM (MRL)", "hyenadna1m": "HyenaDNA (1M)", "esm2": "ESM2",
}


def paper_name(model: str) -> str:
    teacher, _, loss = model.partition(" ")
    return f"{TEACHERS.get(teacher, teacher)} + {loss}"


def load(student: str) -> pd.DataFrame:
    df = pd.read_parquet(STUDENTS[student]).rename(columns={"task": "Task", "configuration": "Model"})
    return df.assign(
        test=df["test_R2"].fillna(df["test_MCC"]),
        val=df["val_R2"].fillna(df["val_MCC"]),
    ).dropna(subset=["test", "val"])


def rows_for(student: str) -> list[dict]:
    df = load(student)
    out = []
    for task in TASKS:
        t = df[df.Task == task]
        base = t[t.Model == "baseline"]["test"]
        kd = t[t.Model != "baseline"]
        g = kd.groupby("Model")["test"].agg(["mean", "std", "count"])
        v = kd.groupby("Model")["val"].mean()

        pick = v.idxmax()                      # selected on validation
        oracle = g["mean"].idxmax()             # selected on test
        b = base.mean()
        out.append({
            "Student": student, "Task": task,
            "Metric": "R2" if task in REGRESSION else "MCC",
            "Baseline": 100 * b, "Baseline_sd": 100 * base.std(),
            "Config": paper_name(pick), "Config_code": pick,
            "Test": 100 * g.loc[pick, "mean"], "Test_sd": 100 * g.loc[pick, "std"],
            "Impr_%": 100 * (g.loc[pick, "mean"] - b) / b,
            "Oracle_config": paper_name(oracle),
            "Oracle_test": 100 * g.loc[oracle, "mean"],
            "Oracle_impr_%": 100 * (g.loc[oracle, "mean"] - b) / b,
            "Same_pick": pick == oracle,
            "n_seeds": int(g.loc[pick, "count"]), "n_pairs": int(len(g)),
        })
    return out


def latex(rows: list[dict], student: str) -> str:
    head = (
        "\\begin{tabular}{llrlrr}\n\\toprule\n"
        "Task & Metric & Undistilled & Selected teacher + loss & Distilled & Impr. \\\\\n"
        "\\midrule\n")
    body = "".join(
        f"{r['Task']} & {r['Metric']} & {r['Baseline']:.2f}$\\pm${r['Baseline_sd']:.2f} & "
        f"{r['Config']} & {r['Test']:.2f}$\\pm${r['Test_sd']:.2f} & "
        f"{r['Impr_%']:+.2f}\\% \\\\\n"
        for r in rows if r["Student"] == student)
    return head + body + "\\bottomrule\n\\end{tabular}\n"


def main() -> None:
    paths.ensure_outs()
    rows = [r for s in STUDENTS for r in rows_for(s)]
    df = pd.DataFrame(rows)

    for s in STUDENTS:
        sub = df[df.Student == s]
        print(f"\n=== {s} — Best KD selected on validation "
              f"({sub.n_pairs.iloc[0]} pairs, {sub.n_seeds.iloc[0]} seeds) ===")
        print(sub[["Task", "Metric", "Baseline", "Config", "Test", "Impr_%",
                   "Oracle_impr_%", "Same_pick"]]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"  max improvement {sub['Impr_%'].max():.2f}%  "
              f"(oracle {sub['Oracle_impr_%'].max():.2f}%)  "
              f"same pick in {int(sub.Same_pick.sum())}/6 tasks")
        tex = paths.TABLES / f"best_kd_val_{s}.tex"
        tex.write_text(latex(rows, s))

    csv = paths.TABLES / "best_kd_val_selected.csv"
    df.to_csv(csv, index=False)
    print(f"\n-> {csv}")


if __name__ == "__main__":
    main()
