"""Compute per-run motif cluster counts and paired tests for Figure S5."""
from pathlib import Path

import numpy as np
from biodistiller.pwm.io import read_pwm
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import wilcoxon

from biodistiller import paths
from biodistiller.analysis.motif_counts import (ARMS, BASELINE_PREFIX, DEFAULT_PREFIX,
                          SEEDS, STUDENTS, TASKS, best_kd_prefix, bh, mean_val_prefix)
from biodistiller.analysis.stats import sign_flip

THRESHOLDS = [0.3, 0.5, 0.7]
METRICS = ["n_clean", "n_targets", "n_motif_clusters_0.3", "n_motif_clusters_0.5", "n_motif_clusters_0.7",
           "median_min_q_sig", "n_q01", "n_q05"]
LOWER_IS_BETTER = {"median_min_q_sig"}
NON_TEST = ["EnsRNA RKD-DA+KD", "BestKD (val-selected)"]
LABEL = {"cnn": "CNN", "explainn": "ExplaiNN"}


def locate(student: str, task: str, prefix: str, seed: int) -> tuple[Path, Path]:
    """The run's PWM file and the annotation tree that annotated it (motif_counts.read_run's rule)."""
    return paths.PWMS / student / task / f"{prefix}_{seed}.npz", paths.ANNOTATIONS


def cluster_labels(pwm: np.ndarray, threshold: float) -> np.ndarray:
    """1-Pearson average-linkage clusters over flattened PWMs."""
    flat = pwm.reshape(pwm.shape[0], -1).astype(np.float64)
    const = flat.std(axis=1) == 0          # undefined correlation: jitter so pdist stays finite
    if const.any():
        flat = flat.copy()
        flat[const] += np.linspace(0, 1e-9, flat.shape[1])
    d = np.nan_to_num(pdist(flat, metric="correlation"), nan=1.0)
    return fcluster(linkage(d, method="average"), t=threshold, criterion="distance")


def run_metrics(student: str, task: str, prefix: str, seed: int) -> dict:
    npz, ann = locate(student, task, prefix, seed)
    run = f"{prefix}_{seed}"
    fdf = pd.read_csv(ann / student / task / f"{run}_filter_annotations.tsv", sep="\t", keep_default_na=False)
    n_clean = len(pd.read_csv(ann / student / task / f"{run}_filter_annotations_clean.tsv", sep="\t",
                              keep_default_na=False))
    annotated = fdf[fdf.annotation.astype(str) != ""]
    targets = {t.strip() for s in annotated.annotation for t in s.split(" / ") if t.strip()}
    rec = {"Student": student, "Task": task, "prefix": prefix, "seed": seed,
           "n_query_filters": len(fdf), "n_annotated": len(annotated), "n_clean": n_clean,
           "n_targets": len(targets)}

    pwm = read_pwm(npz).pwm
    hit_idx = annotated["filter"].astype(int).to_numpy()
    for th in THRESHOLDS:
        lab = cluster_labels(pwm, th)
        rec[f"n_clusters_{th}"] = len(np.unique(lab))
        rec[f"n_motif_clusters_{th}"] = len(set(lab[hit_idx]))

    q = pd.read_csv(ann / "qvals" / student / task / f"{run}_minq.tsv", sep="\t").min_q
    sig = q[q < 0.05]
    rec |= {"median_min_q_sig": float(sig.median()) if len(sig) else np.nan,
            "n_q01": int((q < 0.01).sum()), "n_q05": int((q < 0.05).sum())}
    return rec


def one_sided(a: np.ndarray, b: np.ndarray, lower: bool) -> float:
    if np.isnan(a).any() or np.isnan(b).any() or np.allclose(a, b):
        return np.nan
    return wilcoxon(a, b, alternative="less" if lower else "greater").pvalue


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
                rows += [run_metrics(student, task, prefix, seed) | {"arm": arm} for seed in SEEDS]
    per_run = pd.DataFrame(rows)

    # n_clean must equal Fig 3's, run for run
    ref = pd.read_csv(paths.TABLES / "motif_counts_per_run.csv")
    key = ["Student", "Task", "arm", "prefix", "seed"]
    m = per_run.merge(ref[key + ["n_clean"]], on=key, how="outer", suffixes=("", "_fig3"),
                      indicator=True)
    assert (m._merge == "both").all() and len(m) == len(ref), "runs differ from motif_counts_per_run.csv"
    assert (m.n_clean == m.n_clean_fig3).all(), \
        "n_clean differs from motif_counts_per_run.csv"
    assert (per_run.n_q05 == per_run.n_annotated).all(), "min-q files disagree with the annotation tables"

    cells = []
    for (student, task), g in per_run.groupby(["Student", "Task"], sort=False):
        base = g[g.arm == "Baseline"].set_index("seed").loc[SEEDS]
        for arm in ARMS:
            sub = g[g.arm == arm].set_index("seed").loc[SEEDS]
            r = {"Student": student, "Task": task, "arm": arm, "prefix": sub.prefix.iloc[0]}
            for met in METRICS:
                a, b = sub[met].to_numpy(float), base[met].to_numpy(float)
                r |= {f"{met}_base": np.nanmean(b), f"{met}_arm": np.nanmean(a),
                      f"{met}_p": one_sided(a, b, met in LOWER_IS_BETTER)}
            cells.append(r)
    stats = pd.DataFrame(cells)
    for arm in ARMS:
        sel = stats.arm == arm
        for met in METRICS:
            stats.loc[sel, f"{met}_q"] = bh(stats.loc[sel, f"{met}_p"].to_numpy())

    pooled = []
    for student in STUDENTS:
        base = per_run[(per_run.Student == student) & (per_run.arm == "Baseline")].set_index(["Task", "seed"])
        for arm in ARMS:
            sub = per_run[(per_run.Student == student) & (per_run.arm == arm)].set_index(["Task", "seed"])
            for met in METRICS:
                d = (sub[met] - base[met]).dropna()
                sign = -1 if met in LOWER_IS_BETTER else 1
                pooled.append({"student": LABEL[student], "arm": arm, "metric": met, "n_units": len(d),
                               "base_mean": base[met].mean(), "arm_mean": sub[met].mean(), "mean": d.mean(),
                               "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()),
                               "tasks_improved": int((sign * d.groupby(level=0).mean() > 0).sum()),
                               "p_signflip": sign_flip(d.to_numpy())})
    pooled = pd.DataFrame(pooled)
    pooled["q_BH_nontest"] = np.nan
    for met in METRICS:
        sel = (pooled.metric == met) & pooled.arm.isin(NON_TEST)
        pooled.loc[sel, "q_BH_nontest"] = bh(pooled.loc[sel, "p_signflip"].to_numpy())

    for df, name in [(per_run, "per_run"), (stats, "stats"), (pooled, "pooled")]:
        f = paths.TABLES / f"motif_nonredundant_{name}.csv"
        df.to_csv(f, index=False)

    report(per_run, stats, pooled)


def report(per_run: pd.DataFrame, stats: pd.DataFrame, pooled: pd.DataFrame) -> None:
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("per (student, task): tasks improved of 6 / smallest BH q (within arm and metric)")
    for student in STUDENTS:
        for arm in ARMS:
            s = stats[(stats.Student == student) & (stats.arm == arm)]
            cells = []
            for met in METRICS:
                d = s[f"{met}_arm"] - s[f"{met}_base"]
                up = int(((-d if met in LOWER_IS_BETTER else d) > 0).sum())
                cells.append(f"{met.replace('n_motif_clusters_', 'cl')} {up}/6 q{s[f'{met}_q'].min():.2f}")
            print(f"  {LABEL[student]:<9}{arm:<23}" + "  ".join(cells))

    print("\npooled, arm minus baseline over 30 (task, seed) units")
    print(pooled.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print("\nredundancy funnel, mean per run (all arms):")
    for student in STUDENTS:
        s = per_run[per_run.Student == student]
        a, c, t, k = s.n_annotated.mean(), s.n_clean.mean(), s.n_targets.mean(), s["n_motif_clusters_0.5"].mean()
        print(f"  {LABEL[student]:<9} filters {s.n_query_filters.mean():.0f}  annotated {a:.1f} -> n_clean {c:.1f}"
              f" ({1 - c / a:.0%} removed) -> targets {t:.1f} -> clusters@0.5 {k:.1f} ({1 - k / a:.0%} below annotated)")
    print(per_run.groupby(["Student", "arm"])[["n_annotated", "n_clean", "n_targets", "n_motif_clusters_0.5"]]
          .mean().round(1).to_string())


if __name__ == "__main__":
    main()
