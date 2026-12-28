"""Count deduplicated filters with a significant Tomtom match for Figure 3.
Apply paired one-sided Wilcoxon tests and correct across 12 cells per arm.
Validation selection maximizes the mean score across the five seeds.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from biodistiller import paths
from biodistiller.runtable import (
    BASELINE_PREFIX, DEFAULT_PREFIX, FIG3_ARMS, SEEDS,
    STUDENTS, TASKS, best_kd_prefix, mean_val_prefix,
)

ARMS = FIG3_ARMS[1:]


def read_run(student: str, task: str, prefix: str, seed: int) -> dict | None:
    """Per-run counts from the annotation tree matching the PWM file the run resolves to."""
    if not (paths.PWMS / student / task / f"{prefix}_{seed}.npz").is_file():
        return None
    ann = paths.ANNOTATIONS
    full = ann / student / task / f"{prefix}_{seed}_filter_annotations.tsv"
    clean = ann / student / task / f"{prefix}_{seed}_filter_annotations_clean.tsv"
    if not (full.exists() and clean.exists()):
        return None
    fdf = pd.read_csv(full, sep="\t", keep_default_na=False)
    n_query = len(fdf)                                   # informative filters only
    n_annot = int((fdf["annotation"].astype(str) != "").sum())
    n_clean = len(pd.read_csv(clean, sep="\t", keep_default_na=False))
    return {"Student": student, "Task": task, "prefix": prefix, "seed": seed,
            "n_query_filters": n_query, "n_annotated": n_annot, "n_clean": n_clean,
            "frac_annotated": n_annot / n_query if n_query else np.nan,
            "frac_clean": n_clean / n_query if n_query else np.nan}


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (nan stays nan)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    n = int(ok.sum())
    if n:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * n / np.arange(1, n + 1)
        out = np.empty(n)
        out[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
        q[ok] = out
    return q


def one_sided(a: np.ndarray, b: np.ndarray) -> float:
    return np.nan if np.allclose(a, b) else wilcoxon(a, b, alternative="greater").pvalue


def main() -> None:
    paths.ensure_outs()
    val = mean_val_prefix()
    best_kd = best_kd_prefix()
    rows = []
    for student in STUDENTS:
        for task in TASKS:
            arms = {"Baseline": BASELINE_PREFIX, "EnsRNA RKD-DA+KD": DEFAULT_PREFIX,
                    "BestKD (test-argmax)": best_kd[(student, task)],
                    "BestKD (val-selected)": val[(student, task)]}
            for arm, prefix in arms.items():
                for seed in SEEDS:
                    r = read_run(student, task, prefix, seed)
                    if r is None:
                        raise SystemExit(f"no annotated PWMs: {student} {task} {prefix} seed {seed}")
                    rows.append(r | {"arm": arm})
    per_run = pd.DataFrame(rows)

    recs = []
    for (student, task), g in per_run.groupby(["Student", "Task"], sort=False):
        base = g[g.arm == "Baseline"].set_index("seed").loc[SEEDS]
        for arm in ARMS:
            sub = g[g.arm == arm].set_index("seed").loc[SEEDS]
            a, b = sub.n_clean.to_numpy(float), base.n_clean.to_numpy(float)
            recs.append({"Student": student, "Task": task, "arm": arm, "prefix": sub.prefix.iloc[0],
                         "n_seeds": len(SEEDS), "baseline_mean": b.mean(), "arm_mean": a.mean(),
                         "delta": a.mean() - b.mean(),
                         "baseline_frac": base.frac_clean.mean(), "arm_frac": sub.frac_clean.mean(),
                         "baseline_nquery": base.n_query_filters.mean(),
                         "arm_nquery": sub.n_query_filters.mean(), "status": "ok",
                         "p_onesided": one_sided(a, b),
                         "p_onesided_frac": one_sided(sub.frac_clean.to_numpy(float),
                                                      base.frac_clean.to_numpy(float))})
    stats = pd.DataFrame(recs)
    for arm in ARMS:
        m = stats.arm == arm
        stats.loc[m, "q_BH_within_arm"] = bh(stats.loc[m, "p_onesided"].to_numpy())

    for df, name in [(per_run, "motif_counts_per_run"), (stats, "motif_wilcoxon_fdr")]:
        f = paths.TABLES / f"{name}.csv"
        df.to_csv(f, index=False)

    pd.set_option("display.width", 200)
    print(stats[["Student", "Task", "arm", "prefix", "baseline_mean", "arm_mean", "delta", "p_onesided",
                 "q_BH_within_arm"]].round(4).to_string(index=False))
    for arm in ARMS:
        for student in STUDENTS:
            s = stats[(stats.arm == arm) & (stats.Student == student)]
            print(f"{arm:<24} {student:<12} up {int((s.delta > 0).sum())}/6  "
                  f"p<0.05 {int((s.p_onesided < 0.05).sum())}  q<0.05 {int((s.q_BH_within_arm < 0.05).sum())}")


if __name__ == "__main__":
    main()
