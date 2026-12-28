"""Run-level sign-flip tests for filter information content (IC) and motif counts.

Filters of one run are not independent, so the unit is the (task, seed) run pair:

  IC     arm minus baseline mean filter IC within each window-count bin where both runs have
         >= MIN_FILTERS filters, averaged over bins with weight min(n_arm, n_base). Tested
         per bin and overall.
  motifs clean annotated filters of the arm minus the baseline, from motif_counts_per_run.csv.
"""
import numpy as np
import pandas as pd

from biodistiller import paths
from biodistiller.analysis.ic_stratified import ARMS, EDGES, LABELS, per_filter
from biodistiller.analysis.stats import sign_flip

MIN_FILTERS = 3
STUDENTS = {"cnn": "CNN", "explainn": "ExplaiNN"}


def ic_tests(student: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = per_filter(student).dropna(subset=["ic", "n_windows"])
    df["bin"] = pd.cut(df.n_windows, bins=EDGES, labels=LABELS, right=True)
    cell = df.groupby(["Task", "seed", "arm", "bin"], observed=True).ic.agg(["mean", "count"]).reset_index()
    base = cell[cell.arm == "baseline"].drop(columns="arm")
    units, rows = [], []
    for arm in [a for a in ARMS if a != "baseline"]:
        m = cell[cell.arm == arm].merge(base, on=["Task", "seed", "bin"], suffixes=("_arm", "_base"))
        m = m[(m.count_arm >= MIN_FILTERS) & (m.count_base >= MIN_FILTERS)]
        if m.empty:
            continue
        m["d"] = m.mean_arm - m.mean_base
        m["w"] = np.minimum(m.count_arm, m.count_base)
        u = m.groupby(["Task", "seed"]).apply(lambda g: np.average(g.d, weights=g.w), include_groups=False)
        units.append(u.rename("delta_ic").reset_index().assign(student=STUDENTS[student], arm=arm))
        rows.append(dict(student=STUDENTS[student], arm=arm, bin="all (weighted)", n_units=len(u),
                         n_tasks=u.index.get_level_values(0).nunique(), mean=u.mean(),
                         n_pos=int((u > 0).sum()), p_signflip=sign_flip(u.to_numpy())))
        for lab in LABELS:
            b = m[m.bin == lab].d
            if len(b) >= 3:
                rows.append(dict(student=STUDENTS[student], arm=arm, bin=lab, n_units=len(b),
                                 n_tasks=m[m.bin == lab].Task.nunique(), mean=b.mean(),
                                 n_pos=int((b > 0).sum()), p_signflip=sign_flip(b.to_numpy())))
    return pd.DataFrame(rows), pd.concat(units, ignore_index=True)


def motif_tests() -> pd.DataFrame:
    d = pd.read_csv(paths.OUTS / "tables" / "motif_counts_per_run.csv")
    rows = []
    for (student, arm), g in d[d.arm != "Baseline"].groupby(["Student", "arm"]):
        base = d[(d.Student == student) & (d.arm == "Baseline")].set_index(["Task", "seed"])
        g = g.set_index(["Task", "seed"])
        for col in ["n_clean", "frac_clean"]:
            delta = (g[col] - base[col]).dropna()
            rows.append(dict(student=STUDENTS[student], arm=arm, measure=col, n_units=len(delta),
                             mean=delta.mean(), n_pos=int((delta > 0).sum()), n_neg=int((delta < 0).sum()),
                             p_signflip=sign_flip(delta.to_numpy()),
                             tasks_pos=int((delta.groupby(level=0).mean() > 0).sum())))
    return pd.DataFrame(rows)


def main() -> None:
    f = {"float_format": lambda v: f"{v:.4f}"}
    res, units = zip(*(ic_tests(s) for s in STUDENTS))
    ic = pd.concat(res, ignore_index=True)
    ic.to_csv(paths.OUTS / "tables" / "ic_per_run_tests.csv", index=False)
    pd.concat(units).to_csv(paths.OUTS / "tables" / "ic_per_run_units.csv", index=False)
    print(f"IC, arm minus baseline, window-matched, (task, seed) units (>= {MIN_FILTERS} filters per bin)\n")
    print(ic.to_string(index=False, **f))
    mo = motif_tests()
    mo.to_csv(paths.OUTS / "tables" / "motif_per_run_tests.csv", index=False)
    print("\nMOTIFS, arm minus baseline clean annotated filters, (task, seed) units\n")
    print(mo.to_string(index=False, **f))


if __name__ == "__main__":
    main()
