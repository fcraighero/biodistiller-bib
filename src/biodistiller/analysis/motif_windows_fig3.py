"""Estimate activating windows per filter with the same lower bound for every arm."""
import numpy as np
from biodistiller.pwm.io import read_pwm
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from biodistiller import paths
from biodistiller.analysis.motif_nonredundant import LABEL, NON_TEST, locate
from biodistiller.analysis.stats import sign_flip


def n_lower_bound(filt: np.ndarray) -> float:
    """1 / smallest positive entry over informative rows."""
    v = filt[filt.sum(axis=1) > 0].ravel()
    v = v[v > 0]
    return float(round(1.0 / v.min())) if v.size else np.nan


def run_windows(student: str, task: str, prefix: str, seed: int) -> dict:
    npz, ann = locate(student, task, prefix, seed)
    nw = np.array([n_lower_bound(f) for f in read_pwm(npz).pwm])
    fdf = pd.read_csv(ann / student / task / f"{prefix}_{seed}_filter_annotations.tsv", sep="\t",
                      keep_default_na=False)
    hit = np.zeros(len(nw), bool)
    hit[fdf.loc[fdf.annotation.astype(str) != "", "filter"].astype(int)] = True
    ok = np.isfinite(nw)
    pos, neg = nw[ok & hit], nw[ok & ~hit]
    auc = mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)) if len(pos) and len(neg) else np.nan
    return {"median_windows": float(np.nanmedian(nw)), "auc_windows_annotated": auc,
            "n_annotated": int(hit.sum())}


def main() -> None:
    paths.ensure_outs()
    runs = pd.read_csv(paths.TABLES / "motif_nonredundant_per_run.csv")
    per_run = pd.DataFrame([{"Student": r.Student, "Task": r.Task, "arm": r.arm, "prefix": r.prefix,
                             "seed": r.seed} | run_windows(r.Student, r.Task, r.prefix, r.seed)
                            for r in runs.itertuples()])
    assert (per_run.n_annotated == runs.n_annotated).all(), "annotation tables differ from motif_nonredundant"

    pooled = []
    for student, s in per_run.groupby("Student", sort=False):
        base = s[s.arm == "Baseline"].set_index(["Task", "seed"]).median_windows
        a = s.auc_windows_annotated.dropna()
        for arm in s.arm.unique():
            sub = s[s.arm == arm].set_index(["Task", "seed"])
            rec_ = {"student": LABEL[student], "arm": arm,
                    "auc_mean": sub.auc_windows_annotated.mean(),
                    "auc_p_vs_half": wilcoxon(sub.auc_windows_annotated.dropna() - 0.5).pvalue}
            if arm != "Baseline":
                lr = np.log(sub.median_windows / base.reindex(sub.index)).dropna()
                rec_ |= {"windows_ratio": float(np.exp(lr.mean())), "n_units": len(lr),
                         "n_up": int((lr > 0).sum()), "p_signflip": sign_flip(lr.to_numpy()),
                         "tasks_up": int((lr.groupby(level=0).mean() > 0).sum()),
                         "ratio_min_task": float(np.exp(lr.groupby(level=0).mean()).min()),
                         "ratio_max_task": float(np.exp(lr.groupby(level=0).mean()).max())}
            pooled.append(rec_)
        pooled.append({"student": LABEL[student], "arm": "all runs", "auc_mean": a.mean(),
                       "auc_p_vs_half": wilcoxon(a - 0.5).pvalue})
    pooled = pd.DataFrame(pooled)
    pooled["non_test"] = pooled.arm.isin(NON_TEST)

    for df, name in [(per_run, "per_run"), (pooled, "pooled")]:
        f = paths.TABLES / f"motif_windows_fig3_{name}.csv"
        df.to_csv(f, index=False)

    pd.set_option("display.width", 220)
    print(pooled.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
