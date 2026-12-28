"""Combine foundation model, ensemble and student scores for Figure 1."""
from pathlib import Path

import pandas as pd

from biodistiller import paths

FM_LABELS = dict(rnafm="RNAFM", utrlmteel="UTRLM (TE+EL)", utrlmmrl="UTRLM (MRL)", rnamsm="RNAMSM",
                 ntv3="NT (v3)", hyenadna1m="HyenaDNA (1M)", esm2="ESM2")


def plot_df(fm_csv: Path) -> pd.DataFrame:
    fm = (pd.read_csv(fm_csv).assign(Model=lambda d: d.fm_name.replace(FM_LABELS))
          .rename(columns=dict(metric="Metric", task="Task"))[["Task", "Metric", "Model"]].assign(MGroup="FM"))
    ex = pd.read_parquet(paths.RESULTS / "explainn.parquet").query("configuration == 'baseline'")
    ex = pd.DataFrame(dict(Model="ExplaiNN", Metric=ex["test_R2"].fillna(ex["test_MCC"]),
                           Task=ex["task"], MGroup="Student"))
    cn = pd.read_parquet(paths.RESULTS / "cnn.parquet").query("configuration == 'baseline'")
    cn = pd.DataFrame(dict(Model="CNN", Metric=cn["test_R2"].fillna(cn["test_MCC"]),
                           Task=cn["task"])).drop_duplicates().assign(MGroup="Student")
    en = pd.read_csv(paths.RESULTS / "ensemble_logits_perf.csv")
    en = pd.DataFrame(dict(Metric=en["R2"].fillna(en["MCC"]), Task=en["task"],
                           Model=en["ensemble"].replace(dict(dna="EnsDNA", rna="EnsRNA", mm="EnsMM")),
                           MGroup="Ensemble"))
    return pd.concat([fm, cn, ex, en])
