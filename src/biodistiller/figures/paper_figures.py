"""Export plotting tables and render the manuscript figures.

Layout uses printed points from the top left. The full text width is 185 mm.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D, Bbox  # noqa: E402

from biodistiller import paths  # noqa: E402
from biodistiller.analysis import teacher_ranks  # noqa: E402
from biodistiller.pwm import io as pwm_io  # noqa: E402

ROOT = paths.ROOT
TABLES = paths.OUTS / "tables"
TASKS = ["ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL"]
SET2 = matplotlib.colormaps["Set2"].colors
ARM = {"EnsRNA KD": SET2[1], "EnsRNA RKD-DA+KD": SET2[2], "Self KD": SET2[5], "Self RKD-DA+KD": SET2[6],
       "Self-ensemble RKD-DA+KD": SET2[3], "Label smoothing": SET2[4], "Baseline": SET2[7]}
STUDENT = {"CNN": "#365f91", "ExplaiNN": "#e07b39"}
DATA = paths.FIGURES / "data"
PAPER = paths.FIGURES / "paper"
FONTS = Path(__file__).resolve().parent / "fonts"   # TTFs (SIL OFL) shipped with the package

MM = 1 / 25.4
TEXT_WIDTH = 185 * MM          # \textwidth, contemporary + large

# Layout

FONT = "Liberation Sans"
for _ttf in sorted(FONTS.glob("*.ttf")):
    font_manager.fontManager.addfont(str(_ttf))

SMALL_PT, TEXT_PT, LABEL_PT, TITLE_PT, LETTER_PT = 6, 7, 8, 8, 10
XTICK_ANGLE = 45
STYLE = {
    "font.family": "sans-serif", "font.size": TEXT_PT,
    "axes.titlesize": TEXT_PT, "axes.labelsize": LABEL_PT, "axes.linewidth": 0.8,
    "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "legend.fontsize": TEXT_PT, "legend.frameon": False, "figure.titlesize": LABEL_PT,
    "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.sans-serif": [FONT],
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "mathtext.sf": FONT, "mathtext.cal": FONT,
    "axes.titlelocation": "center", "axes.titlepad": 3,
    "legend.handlelength": 1.2, "legend.handleheight": 0.9, "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.2,
}


def new_figure(height_mm: float, width: float = TEXT_WIDTH, **layout):
    fig = plt.figure(figsize=(width, height_mm * MM), layout="constrained")
    fig.get_layout_engine().set(**({"w_pad": 1 / 72, "h_pad": 2 / 72} | layout))
    return fig


def page_figure(height_pt: float, width: float = TEXT_WIDTH, left_pt: float = 0.0, shift=(0.0, 0.0)):
    """Reserve left_pt for panel letters and shift the contents left and up by the given points."""
    fig = plt.figure(figsize=(width, height_pt / 72))
    fig._left_pt = left_pt
    fig._shift = shift
    return fig


def _xmap(fig):
    W = fig.get_size_inches()[0] * 72
    m = getattr(fig, "_left_pt", 0.0)
    return m - getattr(fig, "_shift", (0, 0))[0], (W - m) / W


def page(fig, squeeze: bool = True):
    """Map printed points to display coordinates, optionally reserving the left margin."""
    H = fig.get_size_inches()[1] * 72
    m, sx = _xmap(fig) if squeeze else (-getattr(fig, "_shift", (0, 0))[0], 1.0)
    H += getattr(fig, "_shift", (0, 0))[1]
    return Affine2D().scale(sx, -1).translate(m, H).scale(1 / 72) + fig.dpi_scale_trans


def axes_pt(fig, x0: float, y0: float, x1: float, y1: float, **kw):
    """Place the axes between two page coordinates in printed points."""
    W, H = fig.get_size_inches() * 72
    m, sx = _xmap(fig)
    x0, x1 = m + sx * x0, m + sx * x1
    y0, y1 = (v - getattr(fig, "_shift", (0, 0))[1] for v in (y0, y1))
    return fig.add_axes((x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H), **kw)


def swatch_legend(fig, items, edge=None, lw=0.0, size=(7.7, 6.9), gap=3.9, **text):
    """Each item gives a label, colour and the midpoint of the swatch's left edge."""
    t = page(fig)
    sw, sh = size
    for label, colour, x, y in items:
        fig.add_artist(Rectangle((x, y - sh / 2), sw, sh, transform=t, facecolor=colour,
                                 edgecolor=edge or "none", linewidth=lw))
        fig.text(x + sw + gap, y, label, transform=t, ha="left", va="center_baseline",
                 **({"fontsize": TEXT_PT} | text))


def _snap(values: dict, tol: float, pick) -> dict:
    """Cluster letters whose coordinate differs by < tol and give each cluster one value."""
    out, keys = {}, sorted(values, key=values.get)
    group = [keys[0]] if keys else []
    for k in keys[1:] + [None]:
        if k is not None and values[k] - values[group[-1]] < tol:
            group.append(k)
            continue
        v = pick(values[g] for g in group)
        out |= {g: v for g in group}
        group = [k]
    return out


def _ink_pieces(axs, r) -> list:
    """Return the visible bounds of each panel element, excluding the background."""
    from matplotlib.axis import Axis
    from matplotlib.spines import Spine
    out = []
    for a in np.atleast_1d(axs):
        if not isinstance(a, matplotlib.axes.Axes):
            out.append(a.get_tightbbox(r))
            continue
        for c in a.get_children():
            if not c.get_visible() or c is a.patch:
                continue
            if isinstance(c, Axis):
                if a.axison:
                    lo, hi = (a.bbox.x0, a.bbox.x1) if c.axis_name == "x" else (a.bbox.y0, a.bbox.y1)
                    for t in c.get_ticklabels():        # only those drawn: ticks inside the view
                        e = t.get_window_extent(r)
                        mid = (e.x0 + e.x1) / 2 if c.axis_name == "x" else (e.y0 + e.y1) / 2
                        if t.get_visible() and t.get_text() and lo - 1 <= mid <= hi + 1:
                            out.append(e)
                    if c.label.get_visible() and c.label.get_text():
                        out.append(c.label.get_window_extent(r))
            elif isinstance(c, Spine):
                if a.axison:
                    out.append(c.get_window_extent(r))
            elif isinstance(c, matplotlib.text.Text) and not c.get_text() and not hasattr(c, "arrow_patch"):
                continue
            else:
                b = c.get_tightbbox(r)
                # drawn clipped to the frame; titles are drawn outside it whatever their clip flag
                if b is not None and c.get_clip_on() and c not in (a.title, a._left_title, a._right_title):
                    b = Bbox.intersection(b, a.bbox)
                out.append(b)
    return [b for b in out if b is not None and np.isfinite(b.extents).all() and b.width + b.height > 0]


def _letter_anchor(pieces: dict, ch: str, r, k: float, gap: float, band: float, clear: float, frame=None):
    """Anchor a letter by its top right corner in pixels, moving it inward to clear nearby panels."""
    bb = pieces[ch]
    top = max(b.y1 for b in bb)
    e = TextPath((0, 0), ch, prop=FontProperties(family=FONT, size=LETTER_PT, weight="bold")).get_extents()
    x1 = min(b.x0 for b in bb) - gap
    box = Bbox.from_extents(x1 - (e.x1 + 1) * k - clear, top - 10 * k - clear, x1 + clear, top + clear)
    if not any(box.overlaps(b) for o, obb in pieces.items() if o != ch for b in obb):
        return x1, top
    x0 = min(b.x0 for b in bb if b.y1 > top - band)
    if frame is not None:
        x0 = min(x0, frame.x0)
    return x0 - gap, top


def letters(fig, panels: dict, gap_mm: float = 1.0, tol_mm: float = 2.0, dx: dict | None = None,
            dy: dict | None = None, band_pt: float = 10.5) -> None:
    """Align panel letters within tol_mm and apply per-letter offsets in points.

    Positive dy moves a letter down. Freeze the layout after aligning the letters.
    """
    k = fig.dpi / 72                                  # pt -> px
    tol = tol_mm * MM * fig.dpi
    host = {}
    for ch, axs in panels.items():
        first = np.atleast_1d(axs)[0]
        host[ch] = first if isinstance(first, matplotlib.axes.Axes) else first.axes
    notes = {}
    # Repeat placement until the layout stabilises, then freeze it.
    for _ in range(5):
        fig.draw_without_rendering()
        r = fig.canvas.get_renderer()
        for n in notes.values():
            n.set_visible(False)                      # measure the ink without the letters
        pieces = {ch: _ink_pieces(axs, r) for ch, axs in panels.items()}
        anchors = {ch: _letter_anchor(pieces, ch, r, k, gap_mm * MM * fig.dpi, band_pt * k, 1.2 * MM * fig.dpi,
                                      host[ch].bbox if host[ch].axison and isinstance(np.atleast_1d(panels[ch])[0],
                                                                                      matplotlib.axes.Axes) else None)
                   for ch in panels}
        rights = _snap({c: a[0] + (dx or {}).get(c, 0) * k for c, a in anchors.items()}, tol, min)
        tops = _snap({c: a[1] - (dy or {}).get(c, 0) * k for c, a in anchors.items()}, tol, max)
        moved = 0.0
        for ch in panels:
            fr = host[ch].get_window_extent(r)
            off = ((rights[ch] - fr.x0) / k, (tops[ch] - fr.y1) / k)
            if ch not in notes:
                notes[ch] = host[ch].annotate(ch, xy=(0, 1), xycoords="axes fraction", xytext=off,
                                              textcoords="offset points", ha="right", va="top",
                                              fontsize=LETTER_PT, fontweight="bold", annotation_clip=False)
                moved = np.inf
            else:
                moved = max(moved, abs(notes[ch].xyann[0] - off[0]), abs(notes[ch].xyann[1] - off[1]))
                notes[ch].xyann = off
            notes[ch].set_visible(True)
        if moved < 0.05 or fig.get_layout_engine() is None and _ > 0:
            break
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    r = fig.canvas.get_renderer()
    for ch, n in notes.items():
        e = n.get_window_extent(r)
        if e.x0 < 0 or e.y1 > fig.bbox.height + 0.5:
            print(f"  WARNING letter {ch} leaves the page: x0 = {e.x0 / k:.1f} pt, top = {(fig.bbox.height - e.y1) / k:.1f} pt")


def save(fig, name: str) -> None:
    """Preserve the canvas dimensions so the printed font sizes stay fixed."""
    PAPER.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png", "pdf", "eps"):
        fig.savefig(PAPER / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"  {PAPER / name}.pdf  {w / MM:.1f} x {h / MM:.1f} mm")


def desaturate(color, prop: float):
    """seaborn.desaturate: boxplot's default saturation=0.75."""
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    return colorsys.hls_to_rgb(h, l, s * prop)


def luminance(color) -> float:
    """seaborn.utils.relative_luminance, for heatmap annotation colour."""
    rgb = np.array(to_rgb(color))
    rgb = np.where(rgb <= .03928, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return float(rgb.dot([.2126, .7152, .0722]))


def log_decade_labels(ax, axis: str = "x", exps=None) -> None:
    """Decade tick labels as a 7 pt "10" with a 5 pt exponent (mathtext would set it at 4.9 pt).
    Call after the limits are final; the axis label is moved out past the drawn labels."""
    lo, hi = sorted(ax.get_xlim() if axis == "x" else ax.get_ylim())
    exps = exps or [e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                    if lo <= 10.0 ** e <= hi]
    if axis == "x":
        ax.set_xticks([10.0 ** e for e in exps], [""] * len(exps))
        for e in exps:
            w = 3.9 * len(str(e).replace("-", "")) + (2.6 if e < 0 else 0)     # exponent width at 5 pt
            ax.annotate("10", (10.0 ** e, 0), xycoords=("data", "axes fraction"), xytext=((7.8 - w) / 2 + 3.9, -12.8),
                        textcoords="offset points", ha="right", va="baseline", fontsize=TEXT_PT)
            ax.annotate(str(e).replace("-", "\u2212"), (10.0 ** e, 0), xycoords=("data", "axes fraction"),
                        xytext=((7.8 - w) / 2 + 4.1, -9.9), textcoords="offset points", ha="left", va="baseline",
                        fontsize=5)
        ax.xaxis.labelpad = 4 + 9
    else:
        ax.set_yticks([10.0 ** e for e in exps], [""] * len(exps))
        for e in exps:
            ax.annotate("10", (0, 10.0 ** e), xycoords=("axes fraction", "data"), xytext=(-7.5, 0),
                        textcoords="offset points", ha="right", va="center_baseline", fontsize=TEXT_PT)
            ax.annotate(str(e), (0, 10.0 ** e), xycoords=("axes fraction", "data"), xytext=(-7.3, 2.6),
                        textcoords="offset points", ha="left", va="baseline", fontsize=5)
        ax.yaxis.labelpad = 14


def patch_handles(labels, palette, edge="#3d3d3d"):
    return [Patch(facecolor=palette[h], edgecolor=edge, linewidth=0.8, label=h) for h in labels]


# Data export

def export_fig1() -> None:
    """Fig 1A-B per-seed scores and the Fig 1C/E rank matrices."""
    from biodistiller.figures import fig1_table_s2 as t2
    perf = t2.plot_df(paths.TABLES / "teacher_performance.csv")
    write(perf.rename(columns={"Model": "model", "MGroup": "group", "Task": "task", "Metric": "metric"})
             [["group", "model", "task", "metric"]], "fig1a_performance")

    teachers = dict(EnsRNA="EnsRNA", EnsDNA="EnsDNA", EnsMM="EnsMM",
                    rnafm="RNAFM", utrlmteel="UTR-LM (TE+EL)", rnamsm="RNAMSM", ntv3="NT (v3)",
                    baseline="Baseline")

    rows = []
    for key, student in [("baselinecnn", "CNN"), ("ExplaiNN", "ExplaiNN")]:
        for model, rank in configuration_ranks(key).items():
            teacher, _, loss = model.partition(" ")
            rows.append(dict(student=student, model_code=model, teacher=teachers[teacher],
                             loss=loss or "Baseline", mean_rank=rank))
    write(pd.DataFrame(rows), "fig1_heatmap")


def tf_name(motif: str) -> str:
    """'MA0493.3 KLF1' -> KLF1, 'ZN281_HUMAN.H11MO.0.A' -> ZNF281 (HOCOMOCO abbreviates ZNF)."""
    # HOCOMOCO names such as MAFB_HUMAN also begin with MA.
    name = motif.split(" ", 1)[1] if motif.startswith("MA") and " " in motif else motif.split("_HUMAN")[0]
    return re.sub(r"^ZN(\d)", r"ZNF\1", name.upper())


def cnn_qvals(task: str, prefix: str) -> pd.DataFrame:
    """Significant (q <= 0.05) best hits per filter across all five CNN seeds."""
    qdir = paths.ANNOTATIONS / "qvals" / "cnn" / task
    fs = sorted(qdir.glob(f"{prefix}_[0-9]*_minq.tsv"))
    assert len(fs) == 5, (task, prefix, fs)
    q = pd.concat([pd.read_csv(f, sep="\t").assign(seed=int(f.name[len(prefix) + 1:].split("_")[0])) for f in fs])
    return q[q.min_q <= 0.05].assign(tf=lambda d: d.best_target.map(tf_name))


def new_motifs(task: str, prefix: str, n: int = 2) -> list[str]:
    """Rank profiles by minimum q after excluding TF labels retained as baseline top hits."""
    q, base = cnn_qvals(task, prefix), set(cnn_qvals(task, "baseline").tf)
    return list(q[~q.tf.isin(base)].groupby("best_target").min_q.min().nsmallest(n).index)


def figure3_logos(val: pd.Series) -> list[tuple[str, str, str, str]]:
    """Validate the four logo slots in plotting order using the selected CNN runs."""
    logos = []
    for panel, task in [("D", "Enhancers"), ("E", "OCR")]:
        prefixes = val[val.index == task]
        if len(prefixes) != 1 or pd.isna(prefixes.iloc[0]) or not prefixes.iloc[0]:
            raise ValueError(f"Figure 3{panel} ({task}) requires one validation-selected CNN prefix")
        prefix = prefixes.iloc[0]
        motifs = new_motifs(task, prefix)
        if len(motifs) != 2 or len(set(motifs)) != 2:
            raise ValueError(
                f"Figure 3{panel} ({task}, {prefix}) requires two distinct motifs, got {motifs!r}. "
                "Check the selected run and baseline annotations."
            )
        logos.extend((panel, task, prefix, motif) for motif in motifs)
    return logos


def export_fig3() -> None:
    """Fig 3B/C significance and the four Fig 3D/E logos."""
    t = pd.read_csv(paths.TABLES / "motif_wilcoxon_fdr.csv")
    t = t.assign(student=t.Student.map({"cnn": "CNN", "explainn": "ExplaiNN"}),
                 arm=t.arm.replace({"BestKD (val-selected)": "Best KD (val-selected)",
                                    "BestKD (test-argmax)": "Best KD (test-argmax)"}))
    t = t.rename(columns={"Task": "task", "p_onesided": "p", "q_BH_within_arm": "q"})
    t = t[["student", "task", "arm", "prefix", "baseline_mean", "arm_mean", "delta", "p", "q"]]
    # Check that the test means match the plotted counts.
    c = read("motif_counts")
    for _, r in t[t.arm.isin(set(c.arm))].iterrows():
        s = c[(c.student == r.student) & (c.task == r.task)]
        assert abs(s[s.arm == r.arm].n_clean.mean() - r.arm_mean) < 1e-9, r.to_dict()
        assert abs(s[s.arm == "Baseline"].n_clean.mean() - r.baseline_mean) < 1e-9, r.to_dict()
    # Panels D and E use the validation-selected CNN from panel B.
    val = t[(t.student == "CNN") & (t.arm == "Best KD (val-selected)")].set_index("task").prefix
    logos = figure3_logos(val)
    rows = []
    for panel, task, prefix, motif in logos:
        q = cnn_qvals(task, prefix)
        qmin, seed, filt = min((r.min_q, r.seed, int(r.filter)) for r in q[q.best_target == motif].itertuples())
        npz = paths.PWMS / "cnn" / task / f"{prefix}_{seed}.npz"
        pwm = pwm_io.read_pwm(npz).pwm[filt].astype(float)
        pwm = pwm / np.where(pwm.sum(1, keepdims=True) == 0, 1, pwm.sum(1, keepdims=True))
        for pos, (a, cc, g, tt) in enumerate(pwm):
            rows.append(dict(panel=panel, task=task, motif=motif, prefix=prefix, seed=seed, filter=filt,
                             q=qmin, pos=pos, A=a, C=cc, G=g, T=tt))
    write(t, "motif_tests")
    write(pd.DataFrame(rows), "fig3_logos")


def export_fig2() -> None:
    """Figures 2 and S9: FM-FM CKA, student-teacher CKA, teacher entropy."""
    plots = paths.FIGURE_INPUTS
    # A: every seed of every FM pair (upper triangle)
    z = np.load(plots / "repr_similarity" / "repr_similarity_matrices_cka.npz", allow_pickle=True)
    fms = ["rnamsm", "utrlmteel", "utrlmmrl", "rnafm", "ntv3", "hyenadna1m", "esm2"]
    rows = [dict(task=t, fm1=a, fm2=b, seed=sd, cka=v) for t in z.files for (a, b, sd), v in z[t].item().items()
            if fms.index(a) < fms.index(b)]
    write(pd.DataFrame(rows), "fig2_cka_fm")

    # B: the FM-average table (6-task ranks), both students
    rows = []
    for student, sub in [("CNN", "cnn"), ("ExplaiNN", "explainn")]:
        f = paths.CKA / sub / "teacher_cka_mean.csv"
        d = pd.read_csv(f)
        rows.append(pd.DataFrame(dict(student=student, fm=d.fm, rank_01=d.rank_01,
                                      cka_baseline=d.cka_baseline_teacher_mean_across_tasks,
                                      cka_distilled=d.cka_distilled_teacher_mean_across_tasks)))
    write(pd.concat(rows), "fig2_cka_student")

    # C, D: teacher entropy
    e = pd.read_csv(plots / "entropy.csv")
    write(e[["task", "fm", "temperature", "entropy_mean", "entropy_std"]], "fig2_entropy")
    # Panel D ranks KD on four classification tasks. Panel B ranks RKD-DA on all six tasks.
    ranks = {label: teacher_ranks.rank_4task(student)
             for label, student in [("CNN", "cnn"), ("ExplaiNN", "explainn")]}
    r = pd.DataFrame([dict(student=s, fm=f, rank_4task=v) for s, d in ranks.items() for f, v in d.items()])
    # Validate the four-task correlations at T=4.
    m = e[e.temperature == 4].groupby("fm").entropy_mean.mean()
    for s, want in [("CNN", 0.681455), ("ExplaiNN", 0.724266)]:
        x = r[r.student == s].set_index("fm").rank_4task
        got = np.corrcoef(x, m[x.index])[0, 1]
        assert abs(got - want) < 1e-5, (s, got)
    write(r, "fig2_teacher_rank_4task")


SANKEY_LABELS = dict(rnafm="RNAFM", utrlmteel="UTRLM (TE+EL)", utrlmmrl="UTRLM (MRL)", rnamsm="RNAMSM",
                     ntv3="NT (v3)", EnsRNA="EnsRNA", EnsDNA="EnsDNA", EnsMM="EnsMM")


def sankey_ranks(fm_csv: Path) -> pd.DataFrame:
    """Rank the models by test mean for each task and average their normalized ranks.

    Select the teacher for RKD-DA+KD and the teacher-loss pair for Best KD
    by the highest five-seed validation mean on each task.
    """
    from biodistiller.analysis.best_kd_val_table import load
    fm = pd.read_csv(fm_csv).rename(columns={"task": "Task", "fm_name": "Model", "metric": "Metric"})
    en = pd.read_csv(paths.RESULTS / "ensemble_logits_perf.csv")
    en = pd.DataFrame(dict(Task=en.task, Model=en.ensemble.map(dict(rna="EnsRNA", dna="EnsDNA",
                                                                     mm="EnsMM")),
                           Metric=en.R2.fillna(en.MCC))).dropna(subset=["Model"])
    teachers = pd.concat([fm, en])
    teachers = (teachers[teachers.Model.isin(SANKEY_LABELS)].assign(Model=lambda d: d.Model.map(SANKEY_LABELS))
                .groupby(["Task", "Model"], as_index=False).Metric.mean())
    undist, dist = [teachers], {"RKD-DA+KD": [teachers], "Best KD": [teachers]}
    picks = []
    for student, label in [("baselinecnn", "CNN"), ("ExplaiNN", "ExplaiNN")]:
        df = load(student)
        undist.append(df[df.Model == "baseline"].groupby("Task", as_index=False).test.mean()
                      .rename(columns={"test": "Metric"}).assign(Model=label))
        kd = df[df.Model != "baseline"].groupby(["Task", "Model"])[["test", "val"]].mean().reset_index()
        for scen, sub in [("RKD-DA+KD", kd[kd.Model.str.endswith(" RKD-DA+KD")]), ("Best KD", kd)]:
            best = sub.loc[sub.groupby("Task")["val"].idxmax()]
            dist[scen].append(pd.DataFrame(dict(Task=best.Task, Model=label, Metric=best.test)))
            picks += [dict(scenario=scen, student=label, task=r.Task, config=r.Model) for r in best.itertuples()]

    def summarise(perf, scen, stage):
        perf = perf.copy()
        perf["rank"] = perf.groupby("Task").Metric.rank(method="average", ascending=False)
        perf["rank_01"] = (perf["rank"] - 1) / (perf.groupby("Task").Model.transform("nunique") - 1)
        return (perf.groupby("Model").agg(rank_01=("rank_01", "mean"), mean_rank=("rank", "mean"),
                                          mean_metric=("Metric", "mean")).reset_index()
                .assign(scenario=scen, stage=stage))
    out = []
    for scen in dist:
        out += [summarise(pd.concat(undist), scen, "Undistilled"), summarise(pd.concat(dist[scen]), scen, "Distilled")]
    out = pd.concat(out).rename(columns={"Model": "model"}).assign(selection="val")
    cfg = pd.DataFrame(picks).groupby(["scenario", "student"]).apply(
        lambda g: "; ".join(f"{r.task}: {r.config}" for r in g.itertuples()), include_groups=False).rename("configs")
    out = out.merge(cfg.reset_index().rename(columns={"student": "model"}).assign(stage="Distilled"),
                    on=["scenario", "stage", "model"], how="left")
    return out[["selection", "scenario", "stage", "model", "rank_01", "mean_rank", "mean_metric", "configs"]]


def export_sankey() -> None:
    write(sankey_ranks(paths.TABLES / "teacher_performance.csv"), "sankey_ranks")


def export_small() -> None:
    """Supp. figures with no run-table logic: parameter counts and train-test leakage."""
    names = {"rnafm": "RNAFM", "rnamsm": "RNAMSM", "utrlmmrl": "UTR-LM (MRL)", "utrlmteel": "UTR-LM (TE+EL)",
             "ntv3": "NT (v3)", "hyenadna1m": "HyenaDNA 1M", "esm2": "ESM2", "explainn": "ExplaiNN",
             "cnn": "CNN"}
    params = pd.read_csv(TABLES / "profile_summary.csv", index_col="model").loc[list(names), "params"]
    write(pd.DataFrame(dict(model=list(names.values()), parameters=params.to_numpy())), "parameters")
    # leakage: % of test sequences also present in train(+val)
    d = pd.read_csv(paths.ANALYSIS / "leakage" / "split_overlap.csv")
    write(d[["task", "dataset", "comparison", "test_unique", "overlap_count",
             "leakage_pct_of_test"]], "leakage")


def export_motif_clusters() -> None:
    """Supp. motif figure: clusters of annotated filters with similar PWMs (1 - r < 0.5) per run,
    from motif_nonredundant.py (the count the text cites; the 0.3 and 0.7 cuts agree)."""
    d = pd.read_csv(paths.TABLES / "motif_nonredundant_per_run.csv")
    d = d[d.arm.isin(["Baseline", "EnsRNA RKD-DA+KD", "BestKD (val-selected)"])]
    d = d.assign(student=d.Student.map({"cnn": "CNN", "explainn": "ExplaiNN"}),
                 arm=d.arm.replace({"BestKD (val-selected)": "Best KD (val-selected)"}))
    write(d.rename(columns={"Task": "task", "n_motif_clusters_0.5": "clusters"})
             [["student", "task", "seed", "arm", "clusters"]], "motif_clusters")


# Shared figure data

def write(df: pd.DataFrame, stem: str) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA / f"{stem}.csv", index=False)
    print("  data  ", DATA / f"{stem}.csv", f"({len(df)} rows)")


def read(stem: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{stem}.csv")


def configuration_ranks(student: str) -> pd.Series:
    """Average each configuration's within-task percentile rank across the six tasks."""
    from biodistiller.analysis.best_kd_val_table import load

    means = load(student).groupby(["Model", "Task"])["test"].mean().reset_index()
    means["Rank"] = means.groupby("Task")["test"].rank(pct=True)
    return means.groupby("Model")["Rank"].mean()


def fig1_top_configs() -> list[str]:
    """Take the union of each student's top three configurations by mean percentile rank.

    Rank within each task including the baseline, then exclude it from selection.
    DISPLAY_ORDER fixes the legend and colours independently of rank.
    """
    DISPLAY_ORDER = ["rnamsm RKD-DA+KD", "EnsRNA KD",
                     "EnsRNA RKD-DA+KD", "EnsRNA VkD+KD",
                     "rnamsm cosKD+KD"]
    top = set()
    for student in ("baselinecnn", "ExplaiNN"):
        rank = configuration_ranks(student).drop("baseline")
        top |= set(rank.nlargest(3).index)
    if top != set(DISPLAY_ORDER):
        raise AssertionError(f"Fig 1D/F selection changed: computed {sorted(top)}, "
                             f"published {sorted(DISPLAY_ORDER)}")
    return DISPLAY_ORDER


def legend_name(model: str) -> str:
    from biodistiller.analysis.best_kd_val_table import TEACHERS
    teacher, _, loss = model.partition(" ")
    return f"{TEACHERS.get(teacher, teacher)} {loss}"


def export_fig1b() -> None:
    from biodistiller.analysis.best_kd_val_table import load, paper_name
    fixed = fig1_top_configs()
    rows = []
    for student, label in [("baselinecnn", "CNN"), ("ExplaiNN", "ExplaiNN")]:
        df = load(student)
        for task in TASKS:
            t = df[df.Task == task]
            base = t[t.Model == "baseline"]["test"].mean()
            kd = t[t.Model != "baseline"]
            pick = kd.groupby("Model")["val"].mean().idxmax()       # selected on VALIDATION
            for model, name in [*((m, legend_name(m)) for m in fixed), (pick, "Best KD (val-selected)")]:
                for _, r in kd[kd.Model == model].iterrows():
                    rows.append(dict(student=label, task=task, config=name, model_code=model,
                                     config_name=paper_name(model), seed=int(r["seed"]),
                                     test=r["test"], baseline_mean=base,
                                     relative_pct=100 * (r["test"] - base) / (base + 1e-8)))
    write(pd.DataFrame(rows), "fig1b_val_selected")


def export_controls() -> None:
    """Compare controls with the benchmark baseline for each task in Figure S3."""
    bench = read("fig1b_val_selected")
    base = bench.groupby(["student", "task"]).baseline_mean.first()
    rows = []
    for student in ["CNN", "ExplaiNN"]:
        d = pd.read_csv(TABLES / f"control_runs_{student.lower()}.csv")
        for r in d.itertuples():
            b = base[student, r.task]
            rows.append(dict(student=student, task=r.task, arm=r.arm, seed=r.seed, score=r.score,
                             baseline_mean=b, relative_pct=100 * (r.score - b) / b))
    bench = bench[bench.config.isin([VAL_PICK, "EnsRNA RKD-DA+KD"])].rename(
        columns={"config": "arm", "test": "score"})
    out = pd.DataFrame(rows)
    write(pd.concat([out, bench[list(out.columns)]]), "controls")


def export_temperature() -> None:
    d = pd.read_csv(TABLES / "temperature_sweep_runs.csv")
    rows = []
    for task, group in d.groupby("task"):
        scores = group.pivot(index="seed", columns="T", values="mcc")
        for temperature in (1, 8):
            for seed, delta in (scores[temperature] - scores[4]).items():
                rows.append(dict(task=task, T=temperature, seed=seed, delta_vs_T4=delta))
    write(pd.DataFrame(rows), "temperature_sweep")


def export_filter_ic() -> None:
    d = pd.read_csv(TABLES / "ic_per_run_units.csv")
    d = d[d.arm == "RKD-DA+KD"].rename(columns={"Task": "task"})
    write(d[["student", "task", "seed", "delta_ic"]], "filter_ic")


def export_motifs() -> None:
    d = pd.read_csv(TABLES / "motif_counts_per_run.csv")
    d = d[d.arm.isin(["Baseline", "EnsRNA RKD-DA+KD", "BestKD (val-selected)"])]
    d = d.assign(student=d.Student.map({"cnn": "CNN", "explainn": "ExplaiNN"}),
                 arm=d.arm.replace({"BestKD (val-selected)": "Best KD (val-selected)"}))
    write(d.rename(columns={"Task": "task"})[["student", "task", "seed", "arm", "n_clean", "prefix"]],
          "motif_counts")


def boxes(ax, groups: list[str], hues: list[str], get, palette: dict, width=0.8, point_size=4,
          fill=0.85, jitter=0.2, lw=0.8, edge="#3d3d3d", point_alpha=0.8):
    """Plot each seed over its box. Fill and jitter are fractions of one hue slot."""
    hw = width / len(hues)
    rng = np.random.default_rng(0)
    for gi, g in enumerate(groups):
        for hi, h in enumerate(hues):
            v = np.asarray(get(g, h), float)
            v = v[~np.isnan(v)]
            if not len(v):
                continue
            x = gi + (hi - (len(hues) - 1) / 2) * hw
            bp = ax.boxplot([v], positions=[x], widths=hw * fill, patch_artist=True, showfliers=False,
                            showcaps=False, medianprops=dict(color=edge, linewidth=lw),
                            whiskerprops=dict(color=edge, linewidth=lw),
                            boxprops=dict(edgecolor=edge, linewidth=lw))
            bp["boxes"][0].set_facecolor(palette[h])
            ax.scatter(x + rng.uniform(-hw * jitter, hw * jitter, len(v)), v, color="black", s=point_size,
                       alpha=point_alpha, linewidths=0, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.475, len(groups) - 0.525)
    ax.grid(True, linewidth=0.3, color="gray", axis="y")
    ax.set_axisbelow(True)



# In order: export_controls reads the csv export_fig1b writes.
SHARED_EXPORTS = [export_fig1b, export_controls, export_temperature,
                  export_filter_ic, export_motifs]


EXPORTS = {"figure1": [export_fig1], "figure3": [export_fig3], "figure2": [export_fig2],
           "figureS9": [export_fig2], "figureS2": [export_sankey],
           "figureS10": [export_small], "figureS1": [export_small],
           "figureS5": [export_motif_clusters]}



# Figure 1

FIG1_MODELS = ["RNAFM", "RNAMSM", "UTRLM (MRL)", "UTRLM (TE+EL)", "NT (v3)", "HyenaDNA (1M)", "ESM2",
               "EnsRNA", "EnsDNA", "EnsMM", "CNN", "ExplaiNN"]
# Extend Set2 with four colours for the remaining models.
FIG1_PAL = {m: SET2[i] for i, m in enumerate(FIG1_MODELS[:8])} | {
    "EnsDNA": "#72e3ff", "EnsMM": "#c4b4fe", "CNN": "#febad5", "ExplaiNN": "#a0e4b4"}
FIG1_NAME = {"RNAFM": "RNA-FM", "RNAMSM": "RNA-MSM", "UTRLM (MRL)": "UTR-LM (MRL)", "UTRLM (TE+EL)": "UTR-LM (TE+EL)",
             "ESM2": "ESM-2"}


def fig1_name(label: str) -> str:
    """'RNAMSM RKD-DA+KD' -> 'RNA-MSM RKD-DA+KD'."""
    for old, new in sorted(FIG1_NAME.items(), key=lambda kv: -len(kv[0])):
        if label.startswith(old):
            return new + label[len(old):]
    return label
FIG1_GROUPS = ["FM", "Ensemble", "Student"]


def fig1_bars(ax, d: pd.DataFrame, tasks: list[str], points: bool) -> None:
    """Bar panel: groups FM | Ensemble | Student per task, seeds as dots."""
    group = d.drop_duplicates("model").set_index("model")["group"]
    x = np.arange(len(tasks))
    for ti, task in enumerate(tasks):
        per = [d[(d.task == task) & (d.group == g)].model.nunique() for g in FIG1_GROUPS]
        bw = (0.8 - 0.05 * (len(FIG1_GROUPS) - 1)) / sum(per)
        pos, p = [], x[ti] - 0.4
        for n in per:
            for _ in range(n):
                pos.append(p)          # left edge passed to a centred bar
                p += bw
            p += 0.05
        i = 0
        for g in FIG1_GROUPS:
            for m in [m for m in FIG1_MODELS if group.get(m) == g]:
                v = d[(d.task == task) & (d.model == m)].metric.to_numpy()
                ax.bar(pos[i], v.mean(), bw, color=FIG1_PAL[m], edgecolor="none", linewidth=0)
                if points:
                    ax.scatter([pos[i]] * len(v), v, color="black", s=4.8, zorder=3, linewidths=0)
                i += 1
    ax.grid(True, linewidth=0.33, color="gray", axis="y")
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)
    ax.set_xticks(x, tasks)


# Legend coordinates give the header edge, divider and swatch positions.
FIG1_LEGEND = [("RNA", 18.8, 21.3, [(24.3, ["RNAFM", "RNAMSM"]), (73.7, ["UTRLM (MRL)", "UTRLM (TE+EL)"])]),
               ("DNA", 164.2, 166.7, [(169.6, ["NT (v3)", "HyenaDNA (1M)"])]),
               ("Protein", 265.6, 267.0, [(270.1, ["ESM2"])]),
               ("Ensemble", 345.0, 347.6, [(349.8, ["EnsRNA", "EnsMM"]), (394.4, ["EnsDNA"])]),
               ("Task\nSpecific", 470.3, 473.2, [(476.2, ["CNN", "ExplaiNN"])])]


def fig1_group_legend(fig, y0: float = 135.25, row: float = 11.1) -> None:
    t = page(fig)
    for head, xh, xr, cols in FIG1_LEGEND:
        fig.text(xh, y0 + (row / 2 if "\n" in head else 0), head, transform=t, ha="right", va="center",
                 fontweight="bold", fontsize=TEXT_PT, linespacing=1.15)
        fig.add_artist(Line2D([xr, xr], [y0 - 5.9, y0 + row + 5.6], transform=t, color="black", linewidth=0.82))
        swatch_legend(fig, [(fig1_name(lab), FIG1_PAL[lab], x, y0 + k * row)
                            for x, labs in cols for k, lab in enumerate(labs)])


def fig1_heatmap(ax, h: pd.DataFrame, student: str, show_x: bool):
    rows = ["Baseline", "NT (v3)", "RNAFM", "RNAMSM", "UTR-LM (TE+EL)", "EnsDNA", "EnsRNA", "EnsMM"]
    cols = ["Baseline", "KD", "cosKD", "RKD-DA", "VkD", "cosKD+KD", "RKD-DA+KD", "VkD+KD"]
    m = (h[h.student == student].pivot(index="teacher", columns="loss", values="mean_rank")
         .reindex(index=rows, columns=cols).to_numpy())
    cmap = matplotlib.colormaps["coolwarm"].with_extremes(bad="white")
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="equal", interpolation="nearest")
    # Tied cells share a competition rank.
    v = np.round(np.nan_to_num(m.ravel(), nan=-1.0), 6)
    third = np.sort(v)[::-1][2]
    for idx in np.flatnonzero(v >= third):
        rank = 1 + int((v > v[idx]).sum())
        i, j = divmod(idx, m.shape[1])
        ax.text(j, i, str(rank), ha="center", va="center", fontsize=TEXT_PT,
                color=".15" if luminance(cmap(m[i, j])) > .408 else "w")
    ax.set_yticks(range(len(rows)), [fig1_name(r) for r in rows])
    ax.set_xticks(range(len(cols)), cols if show_x else [""] * len(cols), rotation=XTICK_ANGLE, ha="right")
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig1_boxes(ax, d: pd.DataFrame, student: str, hues: list[str], pal: dict) -> None:
    s = d[d.student == student]
    boxes(ax, TASKS, hues, lambda t, h: s[(s.task == t) & (s.config == h)].relative_pct, pal,
             point_size=10.9, fill=1.0, jitter=0.03, lw=1.1, edge=BOX_EDGE, point_alpha=1)
    ax.grid(True, linewidth=0.33, color="gray", axis="y")
    ax.axhline(0, color="black", linewidth=0.55)
    ax.set_ylim(-4, 8)
    ax.set_yticks(range(-4, 9, 2))
    ax.set_ylabel("Relative perf.")


BOX_EDGE = (0.3, 0.3, 0.3)       # seaborn's box line grey


def figure1() -> None:
    perf = read("fig1a_performance")
    heat = read("fig1_heatmap")
    box = read("fig1b_val_selected")
    # Keep the exported order so each configuration retains its colour.
    hues = list(dict.fromkeys(box["config"]))
    pal = {h: desaturate(c, 0.75) for h, c in zip(hues, [*SET2[:5], "red"])}

    with plt.rc_context(STYLE | {"axes.linewidth": 0.88, "xtick.major.width": 0.88,
                                 "ytick.major.width": 0.88, "xtick.major.size": 3.3, "ytick.major.size": 3.3}):
        fig = page_figure(468.0, left_pt=4.0, shift=(0, 2.5))   # room for the letters; 1 mm top margin
        axA = axes_pt(fig, 39.0, 9.3, 102.8, 109.8)     # leaves room for B's letter
        axB = axes_pt(fig, 144.7, 9.3, 521.9, 109.8)     # 0.5 mm right margin
        axC = axes_pt(fig, 70.3, 165.4, 172.0, 267.1)
        axE = axes_pt(fig, 70.3, 294.8, 172.0, 396.5)
        axCB = axes_pt(fig, 70.3, 450.4, 172.0, 455.5)
        axD = axes_pt(fig, 215.5, 171.1, 520.6, 278.3)
        axF = axes_pt(fig, 215.5, 300.0, 520.6, 407.2)

        # A: per task, percentile rank of each model's 5-seed mean, averaged over tasks
        m = perf.groupby(["group", "model", "task"], as_index=False).metric.mean()
        m["metric"] = m.groupby("task").metric.rank(pct=True)
        ranks = m.groupby(["group", "model"], as_index=False).metric.mean().assign(task="Rank")
        fig1_bars(axA, ranks, ["Rank"], points=False)
        axA.set_xticks([], [])
        axA.set_xlim(-0.468, 0.41)
        axA.set_ylabel("Overall Rank")
        fig1_bars(axB, perf, TASKS, points=True)
        axB.set_xlim(-0.72, len(TASKS) - 0.34)
        axB.set_ylabel("Metric (R2, MCC)")
        fig1_group_legend(fig)

        fig1_heatmap(axC, heat, "CNN", show_x=False)
        im = fig1_heatmap(axE, heat, "ExplaiNN", show_x=True)
        cb = fig.colorbar(im, cax=axCB, orientation="horizontal", ticks=[0, .25, .5, .75, 1])
        cb.ax.xaxis.set_major_formatter("{x:.2f}")
        cb.outline.set_visible(False)
        fig1_boxes(axD, box, "CNN", hues, pal)
        axD.tick_params(labelbottom=False)
        fig1_boxes(axF, box, "ExplaiNN", hues, pal)
        swatch_legend(fig, [(fig1_name(h), pal[h], x, y) for h, x, y in zip(
            hues, [277.5, 277.5, 277.5, 381.3, 381.3, 381.3], [438.45, 449.95, 461.45] * 2)],
            edge=BOX_EDGE, lw=1.1)
        letters(fig, {"A": axA, "B": axB, "C": axC, "D": axD, "E": axE, "F": axF})
        save(fig, "figure1")


# Figure 3

MOTIF_ARMS = ["Baseline", "EnsRNA RKD-DA+KD", "Best KD (val-selected)"]
MOTIF_PAL = dict(zip(MOTIF_ARMS, ["#4c72b0", "#dd8452", "#dc143c"]))
LOGO_COL = {"A": (0, .5, 0), "C": (0, 0, 1), "G": (1, .65, 0), "T": (1, 0, 0)}  # logomaker 'classic'
_GLYPHS: dict = {}


def draw_logo(ax, pwm: np.ndarray) -> None:
    """Information-content logo: height = IC * p, smallest at the bottom."""
    ic = np.log2(4) + np.sum(pwm * np.log2(pwm + 1e-10), axis=1, keepdims=True)
    heights = np.maximum(ic * pwm, 0)
    fp = FontProperties(family=FONT, weight="bold")
    for i, row in enumerate(heights):
        y = 0.0
        for j in np.argsort(row, kind="stable"):
            h, ch = row[j], "ACGT"[j]
            if h < 1e-3:
                continue
            if ch not in _GLYPHS:
                p = TextPath((0, 0), ch, size=1, prop=fp)
                _GLYPHS[ch] = (p, p.get_extents())
            p, e = _GLYPHS[ch]
            t = Affine2D().translate(-e.x0, -e.y0).scale(0.95 / e.width, h / e.height).translate(i - 0.5, y)
            ax.add_patch(PathPatch(t.transform_path(p), facecolor=LOGO_COL[ch], edgecolor="none"))
            y += h
    ax.set_xlim(-0.5, len(heights) - 0.55)
    ax.set_ylim(0, 2)
    ax.set_yticks([0, 1, 2], ["0.0", "1.0", "2.0"])
    ax.set_xticks(range(0, len(heights), 2))
    for s in ("top", "right", "left"):          # logomaker style: bottom spine only
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.tick_params(length=1.5, width=0.88, pad=2)


MOTIF_EDGE = (0.14, 0.12, 0.12)


def motif_panel(ax, counts: pd.DataFrame, tests: pd.DataFrame, student: str, ystep: int) -> None:
    from matplotlib.ticker import MultipleLocator
    s = counts[counts.student == student]
    boxes(ax, TASKS, MOTIF_ARMS, lambda t, h: s[(s.task == t) & (s.arm == h)].n_clean, MOTIF_PAL,
             width=0.717, fill=0.894, point_size=6.5, jitter=0.2, lw=0.55, edge=MOTIF_EDGE, point_alpha=0.7)
    ax.grid(True, linewidth=0.55, color="#cccccc", axis="y")
    ax.set_ylabel("PWM Motif Hits", labelpad=2)
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    for sp in ax.spines.values():
        sp.set_linewidth(1.1)
        sp.set_color(MOTIF_EDGE)
    ax.tick_params(length=1.5, width=0.88, pad=2)
    # Mark differences that survive the BH correction across the 12 cells.
    hw = 0.717 / len(MOTIF_ARMS)
    t = tests[(tests.student == student) & (tests.arm == MOTIF_ARMS[-1])].set_index("task")
    span = s.n_clean.max() - s.n_clean.min()
    for ti, task in enumerate(TASKS):
        if task in t.index and t.loc[task, "q"] < 0.05:
            stars = "***" if t.loc[task, "q"] < 0.001 else "**" if t.loc[task, "q"] < 0.01 else "*"
            y = s[(s.task == task) & s.arm.isin([MOTIF_ARMS[0], MOTIF_ARMS[-1]])].n_clean.max() + 0.06 * span
            bh = 0.012 * span
            ax.plot([ti - hw, ti - hw, ti + hw, ti + hw], [y, y + bh, y + bh, y], color=MOTIF_EDGE, lw=1.1)
            ax.text(ti, y + bh, stars, ha="center", va="bottom", fontsize=LETTER_PT)


# Figure 3A
DNA_COL = {"A": "#009245", "C": "#0000ff", "G": "#fbb03b", "T": "#ed1c24"}
INK = "#231f20"


class Schematic:
    def __init__(self, ax):
        self.ax, self.t, self.artists = ax, page(ax.figure, squeeze=False), []

    def _add(self, a):
        a.set_transform(self.t)
        a.set_clip_on(False)
        self.ax.add_artist(a)
        self.artists.append(a)
        return a

    def text(self, x, y, s, ha="center", size=TEXT_PT, color=INK, **kw):
        a = self.ax.text(x, y, s, ha=ha, va="baseline", fontsize=size, color=color, transform=self.t,
                         clip_on=False, **kw)
        self.artists.append(a)
        return a

    def line(self, xs, ys, lw=0.55, color=INK, **kw):
        return self._add(Line2D(xs, ys, linewidth=lw, color=color, solid_capstyle="butt", **kw))

    def rect(self, x0, y0, x1, y1, fc="none", ec="none", lw=0.0, **kw):
        return self._add(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc, edgecolor=ec, linewidth=lw, **kw))

    def arrow(self, x0, x1, y):
        a = self.ax.annotate("", xy=(x1, y), xytext=(x0, y), xycoords=self.t, textcoords=self.t,
                             arrowprops=dict(arrowstyle="->", color=INK, lw=0.82, mutation_scale=7,
                                             shrinkA=0, shrinkB=0), annotation_clip=False)
        self.artists.append(a)

    def glyph(self, ch, x0, x1, y0, y1):
        """A nucleotide letter filling the box (x0, y0)-(x1, y1) (y down), logo style."""
        fp = FontProperties(family=FONT, weight="bold")
        if ch not in _GLYPHS:
            p = TextPath((0, 0), ch, size=1, prop=fp)
            _GLYPHS[ch] = (p, p.get_extents())
        p, e = _GLYPHS[ch]
        t = Affine2D().translate(-e.x0, -e.y0).scale((x1 - x0) / e.width, -(y1 - y0) / e.height).translate(x0, y1)
        return self._add(PathPatch(t.transform_path(p), facecolor=DNA_COL[ch], edgecolor="none"))


def draw_schematic(ax) -> list:
    s = Schematic(ax)
    head = dict(size=LABEL_PT, fontweight="bold")
    # (1) one-hot input -> first-layer filters
    s.text(13.6, 8.8, "(1)", ha="left", **head)
    s.text(25.9, 8.8, "Input Sequence", ha="left")
    rows = ["T", "G", "A", "C", "...", "A", "C", "A", "G"]
    base = [18.4, 26.3, 34.2, 42.1, 50.0, 57.9, 65.8, 73.7, 81.6]
    onehot = {"A": "1000", "C": "0001", "G": "0010", "T": "0100"}
    xs = [36.35, 44.95, 53.55, 62.15]
    for r, b in zip(rows, base):
        s.text(25.5, b, r)
        for x, v in zip(xs, onehot.get(r, ["..."] * 4)):
            s.text(x, b, v)
    for y in (20.0, 27.8, 35.7, 59.2, 67.1, 75.0):
        s.line([31.0, 67.5], [y, y])
    for x in (39.9, 48.9, 57.8):
        s.line([x, x], [11.2, 43.5])
        s.line([x, x], [51.5, 83.5])
        s.line([x, x], [43.5, 51.5], lw=0.55)
    for y0, y1 in [(11.2, 43.5), (51.5, 83.5)]:          # translucent green over digits and lines
        s.rect(31.0, y0, 67.5, y1, fc=(0.48, 0.79, 0.26, 0.45))
        s.rect(31.0, y0, 67.5, y1, ec="#8c8c8c", lw=1.1, linestyle=(0, (3.7, 1.6)))
    s.rect(31.0, 43.5, 67.5, 51.5, ec=INK, lw=1.1)
    for (ya, yb) in [(11.2, 22.6), (43.5, 29.7), (51.5, 58.0), (83.5, 65.0)]:
        s.line([67.5, 99.1], [ya, yb])
    cells = {99.1: "RGRRGR", 108.4: "GRRGGG", 126.7: "GRGRGR"}
    edges = [22.6, 29.7, 36.8, 43.8, 50.9, 58.0, 65.1]
    for x0, pat in cells.items():
        for c, ya, yb in zip(pat, edges[:-1], edges[1:]):
            s.rect(x0, ya, x0 + 7.0, yb, fc="#ed1c24" if c == "R" else "#cccccc")
        for y in edges[1:-1]:
            s.line([x0, x0 + 7.0], [y, y])
        s.rect(x0, 22.6, x0 + 7.0, 65.1, ec=INK, lw=0.55)
    s.text(120.95, 45.6, "...")
    for x, lab in [(102.6, "F1"), (111.9, "F2"), (130.15, "F128")]:
        s.text(x, 73.2, lab)
    s.text(118.25, 82.3, "Filters")
    s.text(118.2, 8.8, "CNN Layer 1 (L1)")
    s.line([145.5, 145.5], [21.6, 84.6], lw=1.1)

    # (2) activating sub-sequences -> PWM -> logo -> Tomtom -> significant hits
    s.text(148.4, 8.8, "(2)", ha="left", **head)
    s.text(160.7, 8.8, "L1F1 Activating", ha="left")
    s.text(160.7, 16.6, "Sub-Sequences", ha="left")
    for b, seq in zip([44.3, 52.2, 60.1, 68.0], ["TGAC", "TCAC", "AGAC", "ACAG"]):
        for x, ch in zip([174.6, 179.95, 185.15, 190.15], seq):
            s.text(x, b, ch)
    s.rect(169.6, 36.8, 195.7, 69.4, ec=INK, lw=0.82)
    s.arrow(199.9, 216.1, 53.1)

    s.text(257.7, 8.8, "L1F1 Position Weight")
    s.text(257.7, 16.6, "Matrix (PWM)")
    cx = [235.05, 250.15, 265.3, 281.75]
    for x, n in zip(cx, "1234"):
        s.text(x, 34.5, n)
    pwm = {"A": ["0.5", "0", "1", "0"], "T": ["0.5", "0", "0", "0"], "G": ["0", "0.5", "0", "0.25"],
           "C": ["0", "0.5", "0", "0.75"]}
    for (nt, vals), b in zip(pwm.items(), [44.3, 54.7, 64.7, 74.5]):
        s.text(222.9, b, nt, color=DNA_COL[nt])
        for x, v in zip(cx, vals):
            s.text(x, b, v)
    for y in (46.9, 56.8, 67.5):
        s.line([227.5, 290.6], [y, y])
    for x in (242.6, 257.7, 272.9):
        s.line([x, x], [36.7, 76.9])
    s.rect(227.5, 36.7, 290.6, 76.9, ec=INK, lw=1.1)
    s.arrow(293.0, 308.5, 53.1)

    for ch, box in [("T", (315.7, 323.4, 35.4, 45.1)), ("A", (314.9, 324.0, 46.7, 56.4)),
                    ("G", (326.6, 335.6, 34.7, 45.8)), ("C", (326.9, 335.5, 47.3, 56.4)),
                    ("A", (337.6, 346.7, 35.0, 56.2)), ("C", (349.5, 358.1, 34.3, 50.8)),
                    ("G", (349.2, 358.2, 51.8, 56.9))]:
        s.glyph(ch, *box)
    s.line([312.0, 362.9], [58.1, 58.1], lw=1.1)
    for x, n in zip([319.4, 331.1, 342.15, 353.7], "1234"):
        s.text(x, 64.5, n)
    s.text(337.45, 74.0, "L1F1")

    s.text(374.7, 8.8, "Motif Similarity Search")
    s.text(374.7, 16.6, "with Tomtom")
    for (xa, ya), (xb, yb) in [((365.6, 43.6), (378.5, 43.6)), ((366.2, 36.4), (377.9, 30.4)),
                               ((366.1, 50.7), (378.0, 56.1))]:
        s.line([xa, xb], [ya, yb])
    db = [("TACG", [(385.9, 392.1), (391.5, 398.9), (399.4, 406.3), (407.4, 414.6)], (23.7, 31.8), 34.6),
          ("CTAG", [(386.2, 393.1), (393.8, 400.1), (399.4, 406.8), (407.4, 414.6)], (38.4, 46.5), 49.3),
          ("CGTA", [(386.2, 393.1), (394.1, 401.4), (402.3, 408.6), (408.0, 415.3)], (53.2, 61.4), 64.2)]
    for seq, xs4, (ya, yb), rule in db:
        for ch, (xa, xb) in zip(seq, xs4):
            s.glyph(ch, xa, xb, ya, yb)
        s.line([383.1, 417.9], [rule, rule], lw=1.1)
    s.text(400.5, 74.7, "Motif Database")
    s.text(400.5, 82.6, "(Ex: JASPAR)")
    s.arrow(420.4, 434.6, 53.1)

    x0, xm, x1 = 436.6, 461.3, 488.6
    s.text((x0 + x1) / 2, 8.8, "Motif Hits")
    # EPS requires an opaque background behind the example match.
    s.rect(x0 + 0.3, 56.2, x1 - 0.3, 64.5, fc="#c3e7aa", zorder=1)
    s.line([x0, x1], [44.9, 44.9])
    s.line([xm, xm], [33.4, 72.7])
    s.rect(x0, 33.4, x1, 72.7, ec=INK, lw=0.55)
    s.text((x0 + xm) / 2, 42.6, "Motifs")
    s.text((xm + x1) / 2, 42.6, "q-value")
    for b, (m, q) in zip([55.6, 63.5, 71.4], [("TACG", "0.5"), ("CTAG", "0.02 *"), ("CGTA", "0.2")]):
        s.text(x0 + 2.6, b, m, ha="left")
        s.text(xm + 4.0, b, q, ha="left")
    s.text(x1 + 1.5, 63.2, "Significant", ha="left")
    return s.artists


def figure3() -> None:
    counts, tests, logos = read("motif_counts"), read("motif_tests"), read("fig3_logos")
    k = TEXT_WIDTH * 72 / 478.5
    with plt.rc_context(STYLE):
        fig = page_figure(270.0 * k + 2, left_pt=9.5)
        axA = axes_pt(fig, 0, 0, 1, 1)
        axA.axis("off")
        schematic = draw_schematic(axA)
        axB = axes_pt(fig, 24.9, 87.3, 258.2, 215.3)
        axC = axes_pt(fig, 285.2, 87.1, 518.5, 215.1)
        motif_panel(axB, counts, tests, "CNN", 5)
        motif_panel(axC, counts, tests, "ExplaiNN", 10)
        leg = fig.legend(handles=[Line2D([], [], color=MOTIF_PAL[a], linewidth=4.4, label=a) for a in MOTIF_ARMS],
                         loc="center", bbox_to_anchor=(260.5, 236.5), bbox_transform=page(fig), ncol=3,
                         frameon=True, fancybox=True, edgecolor="#cccccc", framealpha=1, handlelength=1.5,
                         columnspacing=2.0, borderpad=0.35)
        leg.get_frame().set_linewidth(1.1)
        logo_axes = [axes_pt(fig, a, 262.9, a + 108.6, 286.4) for a in (17.0, 146.0, 283.5, 411.9)]
        for ax, (_, g) in zip(logo_axes, logos.groupby(["panel", "motif"], sort=False)):
            draw_logo(ax, g.sort_values("pos")[["A", "C", "G", "T"]].to_numpy())
            ax.set_title(g.motif.iloc[0].replace("_", " "), fontsize=TEXT_PT, pad=1)
        letters(fig, {"A": schematic, "B": axB, "C": axC, "D": logo_axes[0], "E": logo_axes[2]})
        save(fig, "figure3")


# Supplementary figures

HOUSE_BOX = dict(point_size=6, fill=1.0, jitter=0.03, lw=0.8, edge=BOX_EDGE, point_alpha=1)


def not_run(ax, x, y, text="n/a", offset=(2.5, 0), **kw):
    """A small grey marker for a slot whose data are absent (drawn wherever the csv has no rows),
    offset (pt) off the zero line it would otherwise sit on."""
    ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", fontsize=SMALL_PT, color="#8c8c8c",
                zorder=4, **({"ha": "left", "va": "center"} | kw))


def in_design(student: str, arm: str, task: str) -> bool:
    """Whether a control was part of the design: label smoothing is undefined for the regression
    tasks. Only arms in the design get a "not run" marker when their data are absent."""
    return not (arm.startswith("Label smoothing") and task in ("MRL", "APA"))


def control_gain_panel(ax, d, student, hues, pal):
    """Per-task boxes over seeds, then a pooled box with one point per task (its mean over seeds),
    so the pooled box is the mean per-task relative improvement the text reports."""
    s = d[d.student == student]

    def get(t, h):
        a = s[s.arm == h]
        return a.groupby("task").relative_pct.mean() if t == "Pooled" else a[a.task == t].relative_pct

    boxes(ax, [*TASKS, "Pooled"], hues, get, pal, **HOUSE_BOX)
    ax.grid(True, linewidth=0.33, color="gray", axis="y")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(len(TASKS) - 0.5, color="gray", linewidth=0.5)
    ax.set_ylabel("Relative perf. (%)")
    ax.set_title(student, fontsize=TITLE_PT)
    hw = 0.8 / len(hues)
    for gi, t in enumerate(TASKS):                     # absent arms in the design: "not run" in their slot
        for hi, h in enumerate(hues):
            if s[(s.task == t) & (s.arm == h)].relative_pct.dropna().empty and in_design(student, h, t):
                not_run(ax, gi + (hi - (len(hues) - 1) / 2) * hw, 0, "not run", offset=(0, 2), rotation=90,
                        ha="center", va="bottom")


# Compare fixed configurations with the best validation-selected configuration for each task.
VAL_PICK = "Best KD (val-selected)"
CONTROL_HUES = [VAL_PICK, "EnsRNA RKD-DA+KD", "Self RKD-DA+KD", "Self-ensemble RKD-DA+KD", "Label smoothing"]
CONTROL_PAL = ARM | {VAL_PICK: "#dc143c"}


def supp_selfkd_controls() -> None:
    """Self-distillation, self-ensemble and label-smoothing controls (controls).
    An arm or task in the design but without rows in the csv is marked "not run"; arms outside the
    design (label smoothing on regression) are left empty."""
    d = read("controls")
    with plt.rc_context(STYLE):
        fig = new_figure(95, w_pad=3 / 72)
        axA, axB = fig.subplots(2, 1, sharex=True)
        control_gain_panel(axA, d, "CNN", CONTROL_HUES, CONTROL_PAL)
        control_gain_panel(axB, d, "ExplaiNN", CONTROL_HUES, CONTROL_PAL)
        fig.legend(handles=patch_handles(CONTROL_HUES, CONTROL_PAL), loc="outside lower center", ncol=5, columnspacing=1.0)
        fig.align_ylabels([axA, axB])
        letters(fig, {"A": axA, "B": axB})
        save(fig, "figureS3")


def pooled_violins(ax, x0: float, values: list, colours: list, width: float = 0.8) -> None:
    """Violins (with median tick and every unit as a point) in boxes's hue slots of group x0,
    for a pooled group with too many units for a box to show their spread."""
    hw = width / len(values)
    rng = np.random.default_rng(0)
    for hi, (v, c) in enumerate(zip(values, colours)):
        x = x0 + (hi - (len(values) - 1) / 2) * hw
        vp = ax.violinplot([v], positions=[x], widths=hw * 0.95, showextrema=False)
        for body in vp["bodies"]:
            body.set(facecolor=c, edgecolor=BOX_EDGE, linewidth=0.8, alpha=1)
        ax.plot([x - hw * 0.25, x + hw * 0.25], [np.median(v)] * 2, color=BOX_EDGE, linewidth=0.8, zorder=3)
        ax.scatter(x + rng.uniform(-hw * 0.12, hw * 0.12, len(v)), v, color="black", s=HOUSE_BOX["point_size"],
                   linewidths=0, zorder=4)


def supp_motif_nonredundant() -> None:
    """The change in clusters of annotated filters with similar PWMs (1 - r < 0.5)
    against the undistilled student of the same task and seed, per task and pooled over the 30
    (task, seed) units of the sign-flip test."""
    d = read("motif_clusters")
    arms = MOTIF_ARMS[1:]
    with plt.rc_context(STYLE):
        fig = new_figure(95, w_pad=3 / 72)
        axs = fig.subplots(2, 1, sharex=True)
        for ax, student in zip(axs, STUDENT):
            w = d[d.student == student].pivot_table(index=["task", "seed"], columns="arm", values="clusters")
            delta = w[arms].sub(w["Baseline"], axis=0)
            boxes(ax, [*TASKS, "Pooled"], arms,
                     lambda t, h: [] if t == "Pooled" else delta.xs(t)[h], MOTIF_PAL, **HOUSE_BOX)
            pooled_violins(ax, len(TASKS), [delta[h].to_numpy() for h in arms], [MOTIF_PAL[h] for h in arms])
            ax.grid(True, linewidth=0.33, color="gray", axis="y")
            ax.axhline(0, color="black", linewidth=0.5)
            ax.axvline(len(TASKS) - 0.5, color="gray", linewidth=0.5)
            ax.set_ylabel("Δ PWM clusters")
            ax.set_title(student, fontsize=TITLE_PT)
        fig.legend(handles=patch_handles(arms, MOTIF_PAL), loc="outside lower center", ncol=2)
        fig.align_ylabels(axs)
        letters(fig, {"A": axs[0], "B": axs[1]})
        save(fig, "figureS5")


def supp_temperature() -> None:
    temp = read("temperature_sweep")
    with plt.rc_context(STYLE):
        fig = new_figure(52, width=TEXT_WIDTH / 2)
        ax = fig.subplots()
        order = [t for t in TASKS if t in set(temp.task)]
        Ts = [1, 8]
        tpal = dict(zip(Ts, [SET2[0], SET2[3]]))
        boxes(ax, order, Ts, lambda t, T: 100 * temp[(temp.task == t) & (temp["T"] == T)].delta_vs_T4, tpal,
                 **(HOUSE_BOX | dict(width=0.6)))
        ax.grid(True, linewidth=0.33, color="gray", axis="y")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylabel("Δ MCC vs T = 4 (points)")
        fig.legend(handles=[Patch(facecolor=tpal[T], edgecolor="#3d3d3d", linewidth=0.8, label=f"T = {T}") for T in Ts],
                   loc="outside lower center", ncol=2)
        save(fig, "figureS4")


# Figure 2

FM3 = ["rnamsm", "utrlmteel", "utrlmmrl", "rnafm", "ntv3", "hyenadna1m", "esm2"]
FM3_LABEL = dict(zip(FM3, ["RNA-MSM", "UTR-LM (TE+EL)", "UTR-LM (MRL)", "RNA-FM", "NT (v3)", "HyenaDNA (1M)", "ESM-2"]))
ENT_FMS = ["rnamsm", "utrlmteel", "rnafm", "ntv3", "EnsRNA", "EnsDNA", "EnsMM"]
ENT_LABEL = dict(zip(ENT_FMS, ["RNA-MSM", "UTR-LM (TE+EL)", "RNA-FM", "NT (v3)", "EnsRNA", "EnsDNA", "EnsMM"]))
CKA_LABEL = dict(EnsDNA="EnsDNA", EnsMM="EnsMM", EnsRNA="EnsRNA", ntv3="NT (v3)",
                 rnafm="RNA-FM", rnamsm="RNA-MSM", utrlmteel="UTR-LM (TE+EL)")
ENT_TASKS = ["ncRNA", "Enhancers", "OCR", "Subcell"]


def heat_axes(ax, rows: int, cols: int):
    """seaborn.heatmap's look: no spines, short ticks, thin white lines between the cells."""
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.25)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=1.6, width=0.4, pad=2)


def heat_colorbar(fig, im, cax, label: str, ticks, fmt: str):
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.ax.yaxis.set_major_formatter(fmt)
    cb.set_label(label, fontsize=LABEL_PT, labelpad=3)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(length=2, width=0.5, pad=2)
    return cb


def cka_fm_panel(axs, d: pd.DataFrame):
    """Mean CKA over seeds per FM pair, upper triangle of the full 7 x 7 matrix (the
    first column and last row are empty)."""
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="white")   # opaque: EPS has no transparency
    mean = d.groupby(["task", "fm1", "fm2"]).cka.mean()
    labels = [FM3_LABEL[f] for f in FM3]
    for k, (ax, t) in enumerate(zip(axs, TASKS)):
        m = np.full((len(FM3), len(FM3)), np.nan)
        for i, a in enumerate(FM3):
            for j, b in enumerate(FM3):
                if i < j and (t, a, b) in mean.index:
                    m[i, j] = mean[(t, a, b)]
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        heat_axes(ax, len(FM3), len(FM3))
        ax.set_xticks(range(len(FM3)), labels, rotation=XTICK_ANGLE, ha="right", rotation_mode="anchor",
                      fontsize=SMALL_PT)
        ax.set_yticks(range(len(FM3)), labels if k == 0 else [])
        ax.set_title(t, fontsize=TITLE_PT, pad=2)
    return im


SCATTER = dict(s=21, edgecolors="white", linewidths=0.75)        # seaborn scatter style
GRID = dict(linestyle="--", linewidth=0.44, color="#b0b0b0", alpha=0.5)


def rank_axes(ax, x, y, xmargin=0.05, ymargin=0.10, xstep=0.1, ystep=None, ytop=None, xminor=None):
    """Axis limits: data range plus 5% (x) and 10% (y), ticks every xstep/ystep."""
    from matplotlib.ticker import MultipleLocator
    lo, hi = np.min(x), np.max(x)
    ax.set_xlim(lo - xmargin * (hi - lo), hi + xmargin * (hi - lo))
    lo, hi = np.min(y), np.max(y)
    ax.set_ylim(lo - ymargin * (hi - lo), hi + (ytop or ymargin) * (hi - lo))
    ax.xaxis.set_major_locator(MultipleLocator(xstep))
    if xminor:                                   # unlabelled ticks between the labelled ones
        ax.xaxis.set_minor_locator(MultipleLocator(xminor))
        ax.tick_params(axis="x", which="minor", length=1.4, width=0.5)
    if ystep:
        ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2)


def legend_handles():
    from matplotlib.legend_handler import HandlerTuple
    hs = [(Line2D([], [], color=c, marker="o", linestyle="none", markersize=4.3, markeredgecolor="white",
                  markeredgewidth=0.75),
           Line2D([], [], color=c, linestyle="--", linewidth=1.2)) for c in ("#1f77b4", "#d62728")]
    return dict(handles=hs, labels=["Baseline", "Distilled"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                handlelength=2.3)


def cka_student_panel(ax, d: pd.DataFrame, student: str, full_lines: bool = False):
    """Baseline -> distilled (RKD-DA) student-teacher CKA vs rank.
    Each fit is drawn over the data's x range or, with full_lines, over the whole axis (x from 0 to 1)."""
    s = d[d.student == student]
    x, yb, yd = s.rank_01.to_numpy(), s.cka_baseline.to_numpy(), s.cka_distilled.to_numpy()
    xl = np.linspace(0, 1, 50) if full_lines else np.linspace(x.min(), x.max(), 50)
    for y, c in [(yb, "#1f77b4"), (yd, "#d62728")]:
        ax.scatter(x, y, c=c, zorder=3, **SCATTER)
        k, b = np.polyfit(x, y, 1)
        ax.plot(xl, k * xl + b, "--", color=c, linewidth=1.4, zorder=2)
    for xi, b0, d0 in zip(x, yb, yd):
        ax.annotate("", xy=(xi, d0), xytext=(xi, b0), zorder=2,
                    arrowprops=dict(arrowstyle="->", color="#888888", linewidth=0.85,
                                    shrinkA=2.5, shrinkB=2.5))
    ax.set_xlabel("Normalized performance rank (6 tasks)")
    ax.set_ylabel("CKA")
    if full_lines:
        rank_axes(ax, [0, 1], np.r_[yb, yd], xmargin=0, xstep=0.25, ystep=0.05)
        ax.xaxis.set_major_formatter("{x:.2f}")
    else:
        rank_axes(ax, x, np.r_[yb, yd], xstep=0.1, ystep=0.05)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, handletextpad=0.4,
              **legend_handles())
    fits = [((xl[0], k * xl[0] + b), (xl[-1], k * xl[-1] + b), 1.4)
            for k, b in (np.polyfit(x, y, 1) for y in (yb, yd))]
    return place_point_labels(
        ax, {CKA_LABEL[fm]: fm for fm in s.fm},
        [(xi, y, fm, 2.7) for xi, b0, d0, fm in zip(x, yb, yd, s.fm) for y in (b0, d0)],
        fits + [((xi, b0), (xi, d0), 0.8) for xi, b0, d0 in zip(x, yb, yd)])


def entropy_heat_panel(ax, e: pd.DataFrame, T: int = 4):
    """Entropy heatmap: tasks x teachers, each row normalised to sum 1."""
    m = (e[e.temperature == T].pivot(index="task", columns="fm", values="entropy_mean")
         .reindex(index=ENT_TASKS, columns=ENT_FMS).to_numpy())
    m = m / np.nansum(m, axis=1, keepdims=True)
    # sequential, not diverging: entropy shares have no midpoint
    cmap = matplotlib.colormaps["Reds"]
    vmin, vmax = 0.05, float(np.nanmax(m))      # from 0.05: the shares span 0.08-0.19, so starting at 0 leaves little contrast
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")  # square cells
    for i, j in zip(*np.where(~np.isnan(m))):
        ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=TEXT_PT,
                color=".15" if luminance(cmap((m[i, j] - vmin) / (vmax - vmin))) > .408 else "w")
    heat_axes(ax, *m.shape)
    ax.set_xticks(range(len(ENT_FMS)), [ENT_LABEL[f] for f in ENT_FMS], rotation=XTICK_ANGLE, ha="right")
    ax.set_yticks(range(len(ENT_TASKS)), ENT_TASKS)
    return im


def place_point_labels(ax, labels: dict, markers: list, segments: list, max_own=4.25, ratio=2.0,
                       pad=0.6) -> dict:
    """Place labels near their markers, using a leader line when nearby space is occupied.

    Marker and segment coordinates use data units. Radii, padding and cap widths use points.
    Return the distances in mm to the nearest own and other markers, plus the leader flag.
    """
    fig = ax.figure
    fig.draw_without_rendering()
    k = fig.dpi / 72
    pt = lambda xy: np.asarray(ax.transData.transform(xy), float) / k          # data -> display pt
    frame = ax.get_window_extent().transformed(Affine2D().scale(1 / k))
    fx0, fy0, fx1, fy1 = frame.x0 + 1.2, frame.y0 + 1.2, frame.x1 - 1.2, frame.y1 - 1.2   # 1.2 pt off the spines
    mk = [(pt((x, y)), m, r) for x, y, m, r in markers]
    pts = []                                             # obstacle sample points (x, y, clearance)
    for a, b, p in segments:
        A = pt(a)
        if isinstance(b[0], str):                        # ("cap", half width)
            B, A = A + (b[1], 0), A - (b[1], 0)
        else:
            B = pt(b)
        n = max(2, int(np.hypot(*(B - A)) / 0.4) + 1)
        pts += [(*q, p) for q in np.linspace(A, B, n)]
    pts = np.array(pts) if pts else np.zeros((0, 3))
    fp = FontProperties(family=FONT, size=TEXT_PT)

    def dist(c, box):
        return np.hypot(max(box[0] - c[0], 0, c[0] - box[2]), max(box[1] - c[1], 0, c[1] - box[3]))

    def hits(box, q):
        return (box[0] - q[:, 2] < q[:, 0]) & (q[:, 0] < box[2] + q[:, 2]) & \
               (box[1] - q[:, 2] < q[:, 1]) & (q[:, 1] < box[3] + q[:, 2])

    def boxes_around(c, w, h, g):
        """Ink boxes whose nearest edge is g from c: beside (E/W, slid up or down), above/below
        (N/S, slid left to right) and on the diagonals."""
        d = g / np.sqrt(2)
        for f in np.linspace(-0.45, 0.45, 7):
            yield (c[0] + g, c[1] - h / 2 + f * h)                           # E
            yield (c[0] - g - w, c[1] - h / 2 + f * h)                       # W
        for f in np.linspace(0, 1, 9):
            x0 = c[0] - 1.0 - f * (w - 2.0)
            yield (x0, c[1] + g)                                             # N
            yield (x0, c[1] - g - h)                                         # S
        yield from [(c[0] + d, c[1] + d), (c[0] - d - w, c[1] + d), (c[0] + d, c[1] - d - h), (c[0] - d - w, c[1] - d - h)]

    def clear(bx):
        return (fx0 <= bx[0] and fy0 <= bx[1] and bx[2] <= fx1 and bx[3] <= fy1
                and not any(dist(cc, bx) < rr + pad for cc, _, rr in mk)
                and not (len(pts) and hits(bx, pts).any()))

    cands = {}
    for text, model in labels.items():
        e = TextPath((0, 0), text, prop=fp).get_extents()
        w, h = e.width, e.height
        out = []
        for c, m, r in mk:
            if m != model:
                continue
            for g in np.arange(r + 0.5, max_own + 0.01, 0.35):          # direct: next to the marker
                for x0, y0 in boxes_around(c, w, h, g):
                    bx = (x0, y0, x0 + w, y0 + h)
                    own = min(dist(cc, bx) for cc, mm, _ in mk if mm == model)
                    other = min((dist(cc, bx) for cc, mm, _ in mk if mm != model), default=np.inf)
                    if own <= max_own and other >= ratio * own and clear(bx):
                        out.append((0, own, -other, bx, c, e, None))
            for g in np.arange(max_own + 2, 34, 0.7):                   # fallback: with a leader line
                for x0, y0 in boxes_around(c, w, h, g):
                    bx = (x0, y0, x0 + w, y0 + h)
                    if not clear(bx):
                        continue
                    own = min(dist(cc, bx) for cc, mm, _ in mk if mm == model)
                    if min((dist(cc, bx) for cc, mm, _ in mk if mm != model), default=np.inf) < (own if own <= 10 else 4.0):
                        continue        # a short leader must still end nearer its own marker
                    q = np.array([min(max(c[0], bx[0]), bx[2]), min(max(c[1], bx[1]), bx[3])])
                    v = (q - c) / np.hypot(*(q - c))
                    a0, a1 = c + v * (r + 0.6), q - v * 0.6
                    lead = np.linspace(a0, a1, max(2, int(np.hypot(*(a1 - a0)) / 0.4)))
                    if any((np.hypot(*(lead - cc).T) < rr + 0.4).any() for cc, mm, rr in mk if mm != model):
                        continue
                    crosses = int(len(pts) and (np.hypot(*(lead[:, None, :] - pts[None, :, :2]).transpose(2, 0, 1))
                                               < 0.6).any())
                    out.append((1 + crosses, g, 0, bx, c, e, (a0, a1, lead)))
        out = sorted(out, key=lambda t: (t[0], round(t[1], 1), t[2]))
        cands[text] = [c for c in out if c[0] == 0][:80] + [c for c in out if c[0] > 0][:120]
    order = sorted(cands, key=lambda t: sum(c[0] == 0 for c in cands[t]))
    chosen = {}

    def overlap(a, b, p=2.0):
        return a[0] - p < b[2] and b[0] - p < a[2] and a[1] - p < b[3] and b[1] - p < a[3]

    def inbox(lead, b, p=0.5):
        return ((b[0] - p < lead[:, 0]) & (lead[:, 0] < b[2] + p) & (b[1] - p < lead[:, 1]) & (lead[:, 1] < b[3] + p)).any()

    def crossing(l1, l2):
        (p1, p2), (p3, p4) = l1[:2], l2[:2]
        cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return cr(p1, p2, p3) * cr(p1, p2, p4) < 0 and cr(p3, p4, p1) * cr(p3, p4, p2) < 0

    def fits(cand):
        for u, o in chosen.items():
            if cand[6] is not None and o[6] is not None and crossing(cand[6], o[6]):
                return False
            if overlap(cand[3], o[3]):
                return False
            if cand[6] is not None and inbox(cand[6][2], o[3]):
                return False
            if o[6] is not None and inbox(o[6][2], cand[3]):
                return False
        return True

    # Prefer nearby labels without leader lines.
    cost_of = lambda c: 100 * c[0] + (3 if c[0] else 1) * c[1]
    best = {}
    rng = np.random.default_rng(0)
    orders = [order] + [list(rng.permutation(order)) for _ in range(400)]
    for o in orders:
        chosen.clear()
        cost = 0.0
        for t in o:
            pick = next((c for c in cands[t] if fits(c)), None)
            if pick is None:
                cost = np.inf
                break
            chosen[t] = pick
            cost += cost_of(pick)
            if cost >= best.get("cost", np.inf):
                break
        if cost < best.get("cost", np.inf) and len(chosen) == len(order):
            best.update(cost=cost, pick=dict(chosen))
    if "pick" not in best:
        raise RuntimeError("no clear placement for the labels: "
                           + ", ".join(f"{t}: {len(c)} candidates" for t, c in cands.items()))
    out = {}
    for t, (kind, own, nother, bx, c, e, lead) in best["pick"].items():
        anchor = ax.transData.inverted().transform(c * k)
        ax.annotate(t, anchor, xytext=(bx[0] - e.x0 - c[0], bx[1] - e.y0 - c[1]), textcoords="offset points",
                    ha="left", va="baseline", fontsize=TEXT_PT)
        if lead is not None:
            a0, a1, _ = lead
            ends = ax.transData.inverted().transform(np.array([a0, a1]) * k)       # data coords: dpi-proof
            ax.add_line(Line2D(*ends.T, color="#555555", linewidth=0.5, zorder=4, clip_on=False))
        own_d = min(dist(cc, bx) for cc, mm, _ in mk if mm == labels[t])
        oth_d = min((dist(cc, bx) for cc, mm, _ in mk if mm != labels[t]), default=np.inf)
        out[t] = (round(own_d / 72 * 25.4, 2), round(oth_d / 72 * 25.4, 2), "leader" if lead is not None else "")
    return out


def entropy_rank_panel(ax, e: pd.DataFrame, ranks: pd.DataFrame, student: str, T: int = 4,
                       labels=None, xmargin=0.08, inset=0.03, xstep=0.1, xminor=None):
    """Mean entropy over the 4 tasks (+- mean seed std) vs 4-task rank;
    the fit is drawn across the axis, less `inset` at each end."""
    labels = labels or ENT_LABEL
    pts = (e[e.temperature == T].groupby("fm").agg(y=("entropy_mean", "mean"), err=("entropy_std", "mean"))
           .join(ranks[ranks.student == student].set_index("fm").rank_4task).dropna())
    ax.errorbar(pts.rank_4task, pts.y, yerr=pts.err, fmt="o", color="#e07b39", markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.66, elinewidth=0.95, capsize=2.15, capthick=0.66, zorder=3)
    rank_axes(ax, pts.rank_4task, np.r_[pts.y - pts.err, pts.y + pts.err], xmargin=xmargin, ystep=0.1,
              xstep=xstep, xminor=xminor,
              ytop=0.22)    # headroom for the top label at 7 pt
    k, b = np.polyfit(pts.rank_4task, pts.y, 1)
    x0, x1 = ax.get_xlim()
    xl = np.linspace(x0 + inset * (x1 - x0), x1 - inset * (x1 - x0), 50)
    ax.plot(xl, k * xl + b, "--", color="#444444", linewidth=1.2, alpha=0.7, zorder=2)
    ax.set_xlim(x0, x1)
    ax.set_xlabel("Normalized performance rank (4 tasks)")
    ax.set_ylabel("Mean Prediction Entropy")
    segs = [((xl[0], k * xl[0] + b), (xl[-1], k * xl[-1] + b), 1.3)]
    for x, y, er in zip(pts.rank_4task, pts.y, pts.err):
        segs += [((x, y - er), (x, y + er), 0.6), ((x, y - er), ("cap", 2.15), 0.4), ((x, y + er), ("cap", 2.15), 0.4)]
    return place_point_labels(ax, {labels[fm]: fm for fm in pts.index},
                              [(r.rank_4task, r.y, fm, 2.15) for fm, r in pts.iterrows()], segs)


def figure2() -> None:
    fmcka, stcka, ent, ranks = (read(x) for x in ("fig2_cka_fm", "fig2_cka_student", "fig2_entropy",
                                                       "fig2_teacher_rank_4task"))
    W = TEXT_WIDTH * 72
    lbl, cbw, gap = 69.0, 40.0, 7.0             # A: row labels (+ letter), colour bar block, 2.5 mm gaps
    hw = (W - lbl - cbw - 5 * gap) / 6
    ya = 12.0
    yb, s, c = ya + hw + 58.0, 83.0, 16.5        # B-D row top, B/D side, C cell
    xb = 44.0                                    # B frame left: letter, y label, tick labels
    xc = xb + s + 47 + 46                        # C cells left: B legend, letter, C row labels
    with plt.rc_context(STYLE | {"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6}):
        fig = page_figure(yb + s + 33, left_pt=1.5)   # room for the letters next to the hyphenated FM names
        axs = [axes_pt(fig, lbl + k * (hw + gap), ya, lbl + k * (hw + gap) + hw, ya + hw) for k in range(6)]
        x1 = lbl + 6 * hw + 5 * gap
        cax = axes_pt(fig, x1 + 6, ya + 0.14 * hw, x1 + 12, ya + 1.03 * hw)
        im = cka_fm_panel(axs, fmcka)
        heat_colorbar(fig, im, cax, "CKA", np.arange(0, 1.01, 0.2), "{x:.1f}")

        axB = axes_pt(fig, xb, yb, xb + s, yb + s)
        print("   B labels (own mm, other mm):", cka_student_panel(axB, stcka, "CNN"))
        axC = axes_pt(fig, xc, yb, xc + 7 * c, yb + 4 * c)
        im = entropy_heat_panel(axC, ent)
        cax = axes_pt(fig, xc + 7 * c + 5, yb, xc + 7 * c + 10, yb + 4 * c)
        heat_colorbar(fig, im, cax, "Row-normalised\nEntropy", np.arange(0.05, 0.176, 0.025), "{x:.3f}")
        axD = axes_pt(fig, W - 16 - s, yb, W - 16, yb + s)
        print("   D labels (own mm, other mm):",   # labelled every 0.2: at 0.1 the labels nearly touch
              entropy_rank_panel(axD, ent, ranks, "CNN", xstep=0.2, xminor=0.1))
        # two-line x labels: on one line D's would run past the page's right edge
        axB.set_xlabel("Normalized performance\nrank (6 tasks)")
        axD.set_xlabel("Normalized performance\nrank (4 tasks)")
        letters(fig, {"A": axs, "B": axB, "C": [axC, cax], "D": axD})
        save(fig, "figure2")


def supp_explainn_entropy_cka() -> None:
    stcka, ent, ranks = (read(x) for x in ("fig2_cka_student", "fig2_entropy", "fig2_teacher_rank_4task"))
    with plt.rc_context(STYLE | {"axes.linewidth": 0.88, "xtick.major.width": 0.88, "ytick.major.width": 0.88}):
        fig = page_figure(148.5 + 5, shift=(-8.0, 3.0))  # room for the letters; even margins
        axA = axes_pt(fig, 37.1, 6.6, 225.5, 129.2)
        axB = axes_pt(fig, 318.9, 6.6, 515.6, 129.2)
        print("   A labels (own mm, other mm):", cka_student_panel(axA, stcka, "ExplaiNN", full_lines=True))
        print("   B labels (own mm, other mm):", entropy_rank_panel(axB, ent, ranks, "ExplaiNN", xmargin=0.045, inset=0,
                           labels=ENT_LABEL | {"utrlmteel": "UTR-LM (TE+EL)"}))
        letters(fig, {"A": axA, "B": axB})
        save(fig, "figureS9")


# Figure S2

def sankey_panel(ax, d: pd.DataFrame, scenario: str, ox: float) -> None:
    """Rank-transition panel. The axes' data coordinates are page pt, y down."""
    base, hi, muted, ink, grey = "#5b9eb8", "#d1495b", "#64748b", "#111827", "#6b7280"
    lx, rx = ox + 92.95, ox + 166.15                    # circle centres
    row0, pitch = 47.0, 19.06
    sd = d[d.scenario == scenario]
    means = sd.pivot(index="model", columns="stage", values="mean_rank")
    # Tied models share a rank but keep their undistilled order on separate rows.
    means = means.sort_values(["Undistilled", "model"])
    rows = means.rank(method="first").astype(int)
    ranks = means.rank(method="min").astype(int)
    sc = sd.set_index(["stage", "model"]).rank_01
    for m in means.index:
        r0, r1 = rows.loc[m, "Undistilled"], rows.loc[m, "Distilled"]
        y0, y1 = row0 + (r0 - 1) * pitch, row0 + (r1 - 1) * pitch
        stu = m in ("CNN", "ExplaiNN")
        col = hi if stu else base
        ax.annotate("", xy=(rx, y1), xytext=(lx, y0), zorder=4 if stu else 2,
                    arrowprops=dict(arrowstyle="-|>" if stu else "->", color=col if stu else muted,
                                    lw=1.33 if stu else 0.78, alpha=0.95 if stu else 0.62,
                                    linestyle="-" if stu or r1 <= r0 else (0, (4.4, 2.95)),
                                    mutation_scale=7.5 if stu else 6.5, shrinkA=7, shrinkB=7.5))
        ax.scatter([lx, rx], [y0, y1], s=123, color=col, edgecolors="white", linewidths=0.78, zorder=6)
        w = "bold" if stu else "normal"
        for x, y, st, vx in [(lx, y0, "Undistilled", ox + 79.0), (rx, y1, "Distilled", ox + 186.35)]:
            ax.text(x, y, str(ranks.loc[m, st]), color="white", ha="center", va="center_baseline", fontsize=TEXT_PT,
                    fontweight="bold", zorder=7)
            ax.text(vx, y, f"{1 - sc[(st, m)]:.2f}", color=grey, ha="center", va="center_baseline",
                    fontsize=SMALL_PT, fontweight=w)
        ax.text(ox + 66.0, y0, fig1_name(m),
                color=ink, ha="right", va="center_baseline", fontsize=TEXT_PT, fontweight=w)
        ax.text(ox + 201.5, y1, fig1_name(m), color=ink, ha="left", va="center_baseline", fontsize=TEXT_PT, fontweight=w)
    for x, lab in [(lx, "Undistilled"), (rx, "Distilled")]:
        ax.text(x, 25.9, lab, ha="center", va="center_baseline", fontsize=LABEL_PT, color=ink)
    sel = {"RKD-DA+KD": " (val-selected teacher)", "Best KD": " (val-selected)"}[scenario]
    ax.text(ox + 129.55, 7.2, scenario + sel, ha="center",
            va="center_baseline", fontsize=TITLE_PT, color=ink)


def sankey_perf() -> None:
    d = read("sankey_ranks")
    with plt.rc_context(STYLE):
        fig = page_figure(227.7, left_pt=1.0)  # left_pt: room for the hyphenated names
        W = TEXT_WIDTH * 72
        axs = []
        for k, (scen, ox) in enumerate([("RKD-DA+KD", 0.0), ("Best KD", 264.9)]):
            ax = axes_pt(fig, W / 2 * k, 0, W / 2 * (k + 1), 227.7)
            ax.set_xlim(W / 2 * k, W / 2 * (k + 1))
            ax.set_ylim(227.7, 0)
            ax.axis("off")
            sankey_panel(ax, d, scen, ox)
            axs.append(ax)
        letters(fig, {ch: [t for t in ax.texts if t.get_text()] for ch, ax in zip("AB", axs)})
        save(fig, "figureS2")


# Figures S10 and S1

def parameters_plot() -> None:
    """Model parameter counts. Included at 0.8\\linewidth, so drawn 148 mm wide."""
    d = read("parameters").sort_values("parameters", ascending=False)
    with plt.rc_context(STYLE):
        fig = page_figure(167.5, width=0.8 * TEXT_WIDTH)
        ax = axes_pt(fig, 28.9, 12.0, 418.0, 117.5)
        x = np.arange(len(d))
        bars = ax.bar(x, d.parameters, width=0.72, color="#365f91", edgecolor="white", linewidth=0.53, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(1e3, 1e10)
        ax.set_xlim(-0.794, len(d) - 0.203)
        ax.minorticks_off()
        ax.set_ylabel("Number of parameters")
        log_decade_labels(ax, "y", exps=[3, 6, 9])
        ax.set_title("Model parameter counts", fontsize=TITLE_PT, pad=2.5)
        ax.set_xticks(x, d.model, rotation=XTICK_ANGLE, ha="right", rotation_mode="anchor")
        ax.tick_params(length=0, pad=3.5)
        ax.grid(axis="y", color="#9ca3af", linewidth=0.4, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):                       # seaborn whitegrid's light frame
            ax.spines[sp].set_color("#cccccc")
            ax.spines[sp].set_linewidth(0.62)
        for b, v in zip(bars, d.parameters):
            lab = f"{v / 1e3:.0f}K" if v < 1e6 else f"{v / 1e6:.1f}".removesuffix(".0") + "M"
            ax.annotate(lab, (b.get_x() + b.get_width() / 2, v), xytext=(0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=SMALL_PT)
        save(fig, "figureS10")


def perc_leakage() -> None:
    """Train-test sequence overlap. Included at 0.5\\linewidth, so drawn 92.5 mm wide."""
    from matplotlib.ticker import MultipleLocator
    d = read("leakage").set_index("task").reindex(TASKS)
    with plt.rc_context(STYLE):
        fig = page_figure(146.2, width=0.5 * TEXT_WIDTH)
        ax = axes_pt(fig, 26.0, 3.1, 259.1, 119.0)     # leaves room for the 8 pt x label
        x = np.arange(len(TASKS))
        bars = ax.bar(x, d.leakage_pct_of_test, width=0.8, color="#ff7369", edgecolor="#1f1f1f", linewidth=0.51,
                      zorder=3)
        for b, v in zip(bars, d.leakage_pct_of_test):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom",
                    fontsize=SMALL_PT, fontweight="bold")
        ax.set_xticks(x, TASKS)
        ax.set_xlim(-0.692, len(TASKS) - 0.311)
        ax.set_ylim(0, 48.5)
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.set_ylabel("Percentage of Leakage")
        ax.set_xlabel("Downstream Task")
        ax.tick_params(length=1.5, width=0.34)
        ax.grid(True, linestyle="--", linewidth=0.21, color="black", zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.47)
        save(fig, "figureS1")


PLOTS = {"figure1": figure1, "figure3": figure3, "figureS3": supp_selfkd_controls,
         "figureS4": supp_temperature, "figureS5": supp_motif_nonredundant, "figure2": figure2,
         "figureS9": supp_explainn_entropy_cka, "figureS2": sankey_perf,
         "figureS10": parameters_plot, "figureS1": perc_leakage}


def main() -> None:
    """Stages: data (the shared tidy CSVs), export (those + per-figure CSVs), plot, all."""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("data", "export", "plot", "all"))
    parser.add_argument("figures", nargs="*", help=", ".join(PLOTS))
    parser.add_argument("--no-pwm", action="store_true", help="omit Figures 3 and S5")
    args = parser.parse_intermixed_args()
    stage = args.stage
    available = [n for n in PLOTS if not args.no_pwm or n not in {"figure3", "figureS5"}]
    names = args.figures or available
    for name in names:
        if name not in available:
            parser.error(f"Unavailable figure {name}. Choose from {', '.join(available)}")
    if stage in ("data", "export", "all"):
        print("export ->", DATA)
        skip = {export_filter_ic, export_motifs} if args.no_pwm else set()
        for f in SHARED_EXPORTS:          # the tidy CSVs every figure reads
            if f not in skip:
                f()
    if stage in ("export", "all"):
        for n in names:
            for f in EXPORTS.get(n, []):
                f()
    if stage in ("plot", "all"):
        print("plot ->", PAPER)
        for n in names:
            PLOTS[n]()


if __name__ == "__main__":
    main()
