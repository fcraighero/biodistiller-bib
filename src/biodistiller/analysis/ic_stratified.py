"""Compare information content within bins of activating window counts."""
from __future__ import annotations

import argparse

import numpy as np
from biodistiller.pwm.io import read_pwm
import pandas as pd
from scipy.stats import mannwhitneyu

from biodistiller import paths

TASKS = ["ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL"]
SEEDS = [1, 2, 3, 4, 42]
ARMS = {
    "baseline": "baseline",
    "KD": "EnsRNA_KD",
    "VkD+KD": "EnsRNA_VkD+KD",
    "cosKD+KD": "EnsRNA_cosKD+KD",
    "RKD-DA+KD": "EnsRNA_RKD-DA+KD",
}
# Decade bins. A filter built from <=10 windows is noise, and that tail alone
# inflates the pooled ExplaiNN IC drop, so it gets its own bin.
EDGES = [0, 10, 100, 1000, 10000, np.inf]
LABELS = ["<=10", "10-100", "100-1k", "1k-10k", ">10k"]


def ic(filt: np.ndarray) -> float:
    live = filt[filt.sum(axis=1) > 0]
    if live.size == 0:
        return np.nan
    p = live / live.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 2.0 + np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    return float(v.mean())


def per_filter(student: str) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        for arm, prefix in ARMS.items():
            for seed in SEEDS:
                f = paths.PWMS / student / task / f"{prefix}_{seed}.npz"
                if not f.exists():
                    continue
                matrix = read_pwm(f)
                for k, filt in enumerate(matrix.pwm):
                    n = float(matrix.n_windows[k])
                    rows.append({"Task": task, "arm": arm, "seed": seed,
                                 "filter": k, "n_windows": n, "ic": ic(filt)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student", default="explainn",
                    choices=["explainn", "cnn"])
    ap.add_argument("--vs", default="baseline", help="reference arm")
    a = ap.parse_args()
    paths.ensure_outs()

    df = per_filter(a.student).dropna(subset=["ic", "n_windows"])
    if df.empty:
        raise SystemExit("no PWMs found")
    df["bin"] = pd.cut(df.n_windows, bins=EDGES, labels=LABELS, right=True)
    print(f"student = {a.student}   filters = {len(df)}   reference arm = {a.vs}")

    out = []
    for arm in [k for k in ARMS if k != a.vs]:
        sub = df[df.arm.isin([a.vs, arm])]
        tasks = sorted(t for t in sub.Task.unique()
                       if {a.vs, arm} <= set(sub[sub.Task == t].arm.unique()))
        if not tasks:
            continue
        print(f"\n=== {arm} vs {a.vs} — IC difference WITHIN matched window bins ===")
        print(f"  {'bin':8} {'n_ref':>7} {'n_arm':>7} {'IC_ref':>8} {'IC_arm':>8} "
              f"{'delta':>8} {'p':>9}")
        for lab in LABELS:
            r = sub[(sub.arm == a.vs) & (sub.bin == lab) & sub.Task.isin(tasks)].ic
            s = sub[(sub.arm == arm) & (sub.bin == lab) & sub.Task.isin(tasks)].ic
            if len(r) < 20 or len(s) < 20:
                print(f"  {lab:8} {len(r):>7} {len(s):>7}   (too few filters)")
                continue
            p = float(mannwhitneyu(s, r, alternative="two-sided").pvalue)
            d = s.mean() - r.mean()
            print(f"  {lab:8} {len(r):>7} {len(s):>7} {r.mean():8.4f} {s.mean():8.4f} "
                  f"{d:+8.4f} {p:9.2e}")
            out.append({"student": a.student, "arm": arm, "bin": lab,
                        "n_ref": len(r), "n_arm": len(s), "ic_ref": r.mean(),
                        "ic_arm": s.mean(), "delta": d, "p": p,
                        "tasks": ",".join(tasks)})
        # The unstratified figure, for contrast.
        r = sub[(sub.arm == a.vs) & sub.Task.isin(tasks)].ic
        s = sub[(sub.arm == arm) & sub.Task.isin(tasks)].ic
        print(f"  {'POOLED':8} {len(r):>7} {len(s):>7} {r.mean():8.4f} "
              f"{s.mean():8.4f} {s.mean()-r.mean():+8.4f}      (unstratified)")
    if out:
        pd.DataFrame(out).to_csv(
            paths.TABLES / f"ic_stratified_{a.student}.csv", index=False)
        print(f"\n-> {paths.TABLES / f'ic_stratified_{a.student}.csv'}")


if __name__ == "__main__":
    main()
