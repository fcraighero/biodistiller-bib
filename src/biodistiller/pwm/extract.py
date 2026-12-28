"""Extract ACGT position weight matrices from a student checkpoint.

First compute each filter's maximum over all splits. Then count windows above
half that maximum and normalize each position by the number of windows.
Use the configured training batch size and evaluate validation and test in batches
of 128. Preserve the centered window convention for each kernel width.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from biodistiller import paths, runtable
from biodistiller.pwm import io as pwm_io
from biodistiller.runtable import resolve_run_dir

DATA_ROOT = paths.DATA_ROOT
FM_PREDS = paths.FM_PREDS
GEOMETRY = {
    "explainn": dict(kernel_size=19, n_kernels=None),      # None -> cfg.model.num_cnns
    "cnn": dict(kernel_size=12, n_kernels=128),
}

THRESHOLD = 0.5
# Token IDs are PAD=0, UNK=1, A=2, T=3, G=4, C=5.
VOCAB_COLUMNS = [2, 5, 4, 3]        # A, C, G, T
ALPHABET = pwm_io.ALPHABET          # "ACGT"; recorded in every npz written here


def load_biod():
    """Import the data module and the student classes by model name."""
    from biodistiller.models.baseline import baselineCNN
    from biodistiller.models.explainn import ExplaiNN
    from biodistiller.data.datamodule import GenomicDataModule
    return GenomicDataModule, {"explainn": ExplaiNN, "cnn": baselineCNN}


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------------ run table


def load_run_config(run_dir: Path):
    """Load a run's model and task settings and bind the dataset paths."""
    cfg = OmegaConf.load(run_dir / "config.yaml")
    OmegaConf.set_struct(cfg, False)
    cfg.task.paths = {
        "data_root": str(DATA_ROOT),
        "fm_prediction_root": str(FM_PREDS),
    }
    return cfg


def build_model(model_classes: dict, mcfg):
    """Build the student using the parameters accepted by its constructor."""
    cls = model_classes[mcfg.name]
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    kwargs = {
        k: mcfg[k]
        for k in accepted
        if k in mcfg and not OmegaConf.is_missing(mcfg, k) and mcfg[k] is not None
    }
    return cls(**kwargs)


def fast_first_layer(model) -> str:
    """Apply the first ExplaiNN convolution without repeating the input.

    Every group sees the same embedding channels. A single convolution
    computes all filters directly. Later groups receive distinct inputs.
    """
    import torch.nn as nn
    old = model.cnn_model[0]
    nc, ed, k = model.num_cnns, model.embedding_dim, old.kernel_size[0]
    if old.groups != nc:
        return "skipped (first conv is not grouped as expected)"
    new = nn.Conv1d(ed, nc, k)
    with torch.no_grad():
        new.weight.copy_(old.weight.reshape(nc, ed, k))
        new.bias.copy_(old.bias)
    model.cnn_model[0] = new

    def encoder(x):
        x = model.embeddings(x).transpose(1, 2)
        return model.cnn_model(x)          # no repeat

    model.encoder = encoder                # shadows the bound method
    return f"on (Conv1d({ed}->{nc},{k}) replaces repeat+groups={nc})"


def load_weights(model: torch.nn.Module, run_dir: Path) -> Path:
    """Load the checkpoint selected on validation data."""
    ckpt_path = runtable.find_ckpt(run_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = {
        k[len("model."):]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"state_dict mismatch for {ckpt_path.name}: "
            f"missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}"
        )
    model.eval()
    return ckpt_path


# ------------------------------------------------------------------ the passes


def make_loaders(dm, batch_size: int | None, num_workers: int):
    """Deterministic loaders over all three splits.

    `train_split=False` disables the reverse-complement augmentation, so the
    pass is reproducible.

    Batches use task.batch_size for train and 128 for validation and test.
    CNN padding depends on the longest sequence in each batch. Changing batch
    boundaries changes which windows are counted.
    An explicit batch_size overrides all three splits.

    num_workers must stay 0: GenomicDataModule.setup defines collate_fn as a
    LOCAL closure, which spawn cannot pickle.
    """
    from functools import partial

    from torch.utils.data import DataLoader

    collate = partial(dm.collate_fn, train_split=False)
    return [
        (
            split,
            DataLoader(
                dm.ds_splits[key],
                batch_size=(batch_size if batch_size is not None else
                            int(dm.cfg.batch_size) if split == "train" else 128),
                shuffle=False,
                collate_fn=collate,
                num_workers=num_workers,
            ),
        )
        for split, key in (("train", "train"), ("val", "validation"), ("test", "test"))
    ]


@torch.no_grad()
def pass1_running_max(model, loaders, device, n_kernels, hook_out, limit=None):
    """Per-filter maximum activation over train+val+test, plus test logits.

    Each batch is reduced immediately, so activation maps are not retained.
    """
    running_max = torch.full((n_kernels,), -float("inf"))
    test_logits, embeddings, n_seen = [], {}, 0
    for split, loader in loaders:
        emb_split = []
        for i, batch in enumerate(loader):
            if limit is not None and i >= limit:
                break
            x = batch["seq"].to(device)
            hook_out.clear()
            logits, emb = model(x)
            assert len(hook_out) == 1, f"expected 1 hooked tensor, got {len(hook_out)}"
            fmaps = hook_out[0]
            running_max = torch.maximum(running_max, fmaps.amax(dim=(0, 2)).float().cpu())
            emb_split.append(emb.float().cpu().numpy())
            if split == "test":
                test_logits.append(logits.float().cpu())
            n_seen += x.shape[0]
        embeddings[split] = np.concatenate(emb_split) if emb_split else np.empty((0,))
    return running_max, test_logits, embeddings, n_seen


@torch.no_grad()
def pass2_windows(model, loaders, device, running_max, kernel_size, hook_out, limit=None):
    """Count tokens at each offset from each above-threshold activation.

    Multiplying indicator matrices avoids materializing a list of windows.
    Each dot product sums at most batch_size * output_length zeros or ones.
    That sum is exact in float32 for the batch sizes allowed here. Accumulate
    the per-batch counts as int64.
    """
    from torch.nn.functional import one_hot, pad

    filters = running_max.numel()
    width = kernel_size
    counts = torch.zeros((filters, width, 6), device=device, dtype=torch.int64)
    threshold = (running_max * THRESHOLD).to(device)[None, :, None]
    n_seen = 0
    for _, loader in loaders:
        for i, batch in enumerate(loader):
            if limit is not None and i >= limit:
                break
            x = batch["seq"].to(device)
            hook_out.clear()
            model(x)
            active = hook_out[0] > threshold
            size, channels, length = active.shape
            if channels != filters or size * length >= 2**24:
                raise ValueError(f"Unexpected activation dimensions {active.shape}")
            tokens = pad(x, (width // 2, width - width // 2))
            mask = active.permute(1, 0, 2).reshape(filters, size * length).float()
            bases = one_hot(tokens, 6).float()
            positions = bases.unfold(1, width, 1)[:, :length]
            windows = positions.permute(0, 1, 3, 2).reshape(size * length, width * 6)
            counts += (mask @ windows).reshape(filters, width, 6).long()
            n_seen += size
    return counts.cpu().numpy(), n_seen


def build_pwm(counts):
    """counts/n per position, reordered to the ACGT column convention."""
    n_windows = counts[:, 0, :].sum(axis=1)
    empty = np.flatnonzero(n_windows == 0)
    if empty.size:
        raise RuntimeError(f"filter {empty[0]} has no activating windows")
    pwm = counts / n_windows[:, None, None]
    return pwm[:, :, VOCAB_COLUMNS], n_windows


# ------------------------------------------------------------------- the gate


def gate_logits(cfg, logits: torch.Tensor, run_dir: Path) -> str:
    """Check held-out predictions in dataset order."""
    task_name = cfg.task.task_name
    csv = run_dir / "test_predictions.csv"
    if not csv.exists():
        return "FAIL missing test_predictions.csv"
    if task_name == "multilabel":
        ref = pd.read_csv(csv, dtype={"y_pred": str},
                          keep_default_na=False)["y_pred"]
        width = cfg.task.num_classes
        if tuple(logits.shape) != (len(ref), width) or not len(ref):
            return f"FAIL shape {tuple(logits.shape)} vs {(len(ref), width)}"
        if not ref.str.fullmatch(f"[01]{{{width}}}").all():
            return f"FAIL expected {width} binary labels per row"
        if not torch.isfinite(logits).all():
            return "FAIL nonfinite logits"
        bits = (logits.sigmoid() > 0.5).int().tolist()
        got = ["".join(map(str, row)) for row in bits]
        errors = sum(a != b for a, b in zip(got, ref))
        if errors:
            return f"FAIL {errors}/{len(ref)} multilabel rows differ"
        return f"PASS (labels identical, n={len(ref)})"

    ref = pd.read_csv(csv)["y_pred"].values
    if task_name == "multiclass":
        # Predicted labels are discrete, so backend float noise rarely changes them.
        got = logits.argmax(1).numpy()
        if got.shape != ref.shape:
            return f"FAIL shape {got.shape} vs {ref.shape}"
        n_bad = int((got != ref).sum())
        if n_bad == 0:
            return f"PASS (labels identical, n={len(ref)})"
        # A near-tie between the top two classes can flip under ~1e-3 logit
        # drift, so allow up to 0.1% of labels to differ.
        frac = n_bad / len(ref)
        if frac <= 1e-3:
            return (f"PASS~ ({n_bad}/{len(ref)} labels differ = {frac*100:.3f}%, "
                    f"borderline argmax flips)")
        return f"FAIL {n_bad}/{len(ref)} labels differ ({frac*100:.2f}%)"

    got = logits.squeeze().numpy()
    if got.shape != ref.shape:
        return f"FAIL shape {got.shape} vs {ref.shape}"
    diff = np.abs(got - ref).max()

    # The exponential activation can amplify backend rounding differences.
    if np.allclose(got, ref, atol=1e-5):
        return f"PASS (max abs diff {diff:.3e}, atol=1e-5)"
    # Check correlation and maximum error relative to the reference spread.
    sd = float(np.std(ref))
    corr = float(np.corrcoef(got, ref)[0, 1])
    if corr > 0.9999 and diff < 0.05 * sd:
        return (f"PASS~ (max abs diff {diff:.3e} = {diff/sd:.1%} of the target SD, "
                f"r={corr:.8f}; exceeds atol=1e-5 but is within "
                f"the torch/backend tolerance)")
    return (f"FAIL (max abs diff {diff:.3e} = {diff/sd:.1%} of the target SD, "
            f"r={corr:.6f})")


def gate_published_pwm(pwm: np.ndarray, n_windows: np.ndarray,
                       student: str, task: str, name: str, ref_path=None,
                       budget_windows: float = 4.0, budget_frac: float = 0.01) -> str:
    """Compare filters using the absolute and relative window budgets."""
    ref_path = Path(ref_path) if ref_path else paths.ROOT / "data" / "pwms_acgt" / student / task / f"{name}.npz"
    if not ref_path.exists():
        return "SKIP (no published PWM for this cell)"
    ref = pwm_io.read_pwm(ref_path).pwm
    if ref.shape != pwm.shape:
        return f"FAIL shape {pwm.shape} vs published {ref.shape}"

    per_filter = np.abs(ref - pwm).reshape(ref.shape[0], -1).max(axis=1)
    implied = per_filter * n_windows          # ~ how many windows moved
    n_filters = ref.shape[0]
    identical = int((per_filter <= 1e-9).sum())
    corr = float(np.corrcoef(ref.ravel(), pwm.ravel())[0, 1])
    worst = float(implied.max())

    # By default, 4 windows or 1% of that filter's own windows, whichever is larger.
    budget = np.maximum(budget_windows, budget_frac * n_windows)
    over = implied > budget
    # Report the filter that comes CLOSEST to its own budget, not the one with
    # the largest absolute delta: those are usually different filters.
    j = int(np.argmax(implied / budget))
    tight = (f"filter {j} off by {implied[j]:.1f} of {n_windows[j]} windows "
             f"= {implied[j] / max(n_windows[j], 1):.2%}")

    alpha = f"; columns {ALPHABET}"
    if identical == n_filters:
        return f"PASS ({n_filters}/{n_filters} filters bit-identical){alpha}"
    if not over.any():
        return (f"PASS~ ({identical}/{n_filters} filters bit-identical, "
                f"tightest: {tight}; largest absolute {worst:.1f} windows, "
                f"r={corr:.8f}){alpha}")
    return (f"FAIL ({identical}/{n_filters} bit-identical; {tight}, "
            f"r={corr:.8f}){alpha}")


def model_name_for(cfg, seed) -> str:
    """Return the PWM name for a training configuration."""
    if not cfg.get("kd") or not cfg.kd.fm_names:
        return f"baseline_{seed}"
    teacher = cfg.kd.fm_names[0].rsplit("_", 2)[0]
    labels = {"kd": "KD", "coskd": "cosKD", "rkd_da": "RKD-DA", "vkd": "VkD"}
    terms = [labels[term.name] for term in cfg.kd.losses.values()]
    terms.sort(key=lambda name: name == "KD")
    return f"{teacher}_{'+'.join(terms)}_{seed}"


def process_run(row, args, device, GenomicDataModule, model_classes, dm_cache):
    student = row["student"]
    task = row["task"]
    seed = int(row["seed"])
    run_dir = row.get("_run_dir") or resolve_run_dir(
        student, task, runtable.model_prefix(row["configuration"]), seed, paths.STUDENT_RUNS)
    cfg = load_run_config(run_dir)
    if row.get("_paper") and (cfg.model.name != student or cfg.task.dataset_sname != task
                              or int(cfg.model.seed) != seed or model_name_for(cfg, seed) != row["_name"]):
        raise ValueError(f"{run_dir}: model, loss, task or seed disagrees with the run table")
    name = row.get("_name") or model_name_for(cfg, seed)

    out = Path(row["_out"]) if row.get("_out") else paths.PWMS_OUT / student / task / f"{name}.npz"
    if out.exists() and not args.overwrite:
        raise SystemExit(f"REFUSING to overwrite existing {out} -- pass --overwrite")

    geom = GEOMETRY[student]
    kernel_size = geom["kernel_size"]
    n_kernels = geom["n_kernels"] or int(cfg.model.num_cnns)

    # one datamodule per task: setup() tokenises and filters all three splits
    # min_length is in the key because collate_fn reads it from the CACHED
    # datamodule's cfg: two runs that differ in it must not share one.
    key = (task, str(cfg.task.modality), str(cfg.task.min_length), int(cfg.task.batch_size))
    if key not in dm_cache:
        t0 = time.time()
        dm_cache[key] = GenomicDataModule(cfg.task).setup()
        sizes = {k: len(v) for k, v in dm_cache[key].ds_splits.items()}
        print(f"  datamodule {task}/{cfg.task.modality} in {time.time()-t0:.1f}s  {sizes}")
    dm = dm_cache[key]

    model = build_model(model_classes, cfg.model)
    load_weights(model, run_dir)
    if args.fast_first_layer and student == "explainn":
        fast_first_layer(model)
    model = model.to(device)

    hook_out: list[torch.Tensor] = []
    # cnn_model[2] is the ExpActivation output for ExplaiNN and the first-layer
    # activation for the CNN -- the same index works for both students.
    handle = model.cnn_model[2].register_forward_hook(
        lambda m, i, o: hook_out.append(o.detach())
    )

    loaders = make_loaders(dm, args.batch_size, args.num_workers)
    limit = args.limit_batches if args.dry_run else None

    t0 = time.time()
    running_max, test_logits, embeddings, n1 = pass1_running_max(
        model, loaders, device, n_kernels, hook_out, limit
    )
    t1 = time.time()
    counts, n2 = pass2_windows(
        model, loaders, device, running_max, kernel_size, hook_out, limit
    )
    t2 = time.time()
    handle.remove()

    rate = (n1 + n2) / max(t2 - t0, 1e-9)
    print(f"  {task} seed {seed}: pass1 {t1-t0:.1f}s  pass2 {t2-t1:.1f}s  "
          f"{n1+n2} seq-forwards  {rate:.0f} seq/s  ckpt={ckpt.name}")

    if args.dry_run:
        per_filter = counts[:, 0, :].sum(axis=1)
        print(f"    DRY RUN: running_max[:4]={running_max[:4].tolist()}  "
              f"filters with windows: {int((per_filter > 0).sum())}/{n_kernels}  "
              f"windows={int(per_filter.sum())}  (nothing written)")
        return None

    pwm, n_windows = build_pwm(counts)

    if args.check or args.dry_run:
        verdicts = []
        if test_logits:
            v = gate_logits(cfg, torch.cat(test_logits), run_dir)
            verdicts.append(("A/logits", v))
            print(f"    gate A (logits):    {v}")
        v = gate_published_pwm(pwm, n_windows, student, task, name)
        verdicts.append(("C/published", v))
        print(f"    gate C (published): {v}")
        # PASS~ is an accepted outcome (cross-environment float drift).
        # FAIL blocks writing unless --force is given.
        hard = [n for n, v in verdicts if v.startswith("FAIL")]
        if hard and not args.force:
            raise SystemExit(
                f"REFUSING to write {out.name}: gate(s) {hard} failed. "
                f"Investigate, or pass --force if this is understood."
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, pwm=pwm, n_windows=n_windows, running_max=running_max.numpy(),
                 alphabet=ALPHABET)
    os.replace(tmp, out)
    try:
        shown = out.relative_to(paths.ROOT)
    except ValueError:
        shown = out
    print(f"    wrote {shown}  pwm{pwm.shape}  "
          f"windows/filter median {int(np.median(n_windows))}")

    if args.embeddings:
        emb_out = paths.OUTS / "embeddings" / student / task / f"{name}.npz"
        emb_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(emb_out, **embeddings)

    return out


def extract_paper(args):
    """Use one checkpoint per selected run, even when two arms select it."""
    table = runtable.resolve(list(runtable.STUDENTS), runtable.TASKS, runtable.FIG3_ARMS,
                             runtable.SEEDS, paths.RESULTS, paths.STUDENT_RUNS,
                             require_ckpt=True)
    keys = ["student", "task", "prefix", "seed"]
    runs = table.drop_duplicates(keys + ["ckpt"])
    if runs.duplicated(keys).any() or runs.ckpt.duplicated().any():
        raise ValueError("Figure runs and checkpoints must map one to one")
    os.environ["BIOD_SPLIT_MANIFEST"] = str(paths.ROOT / "deposit/splits.json")
    device = pick_device(args.device)
    dm, models = load_biod()
    for (student, task), group in runs.groupby(["student", "task"], sort=False):
        cache = {}
        for run in group.itertuples():
            row = {"student": student, "task": task, "seed": run.seed,
                   "_name": f"{run.prefix}_{run.seed}", "_run_dir": Path(run.run_dir),
                   "_paper": True}
            process_run(row, args, device, dm, models, cache)
        cache.clear()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", default="MRL",
                   help="comma-separated task short names, or 'all'")
    p.add_argument("--student", default="explainn", choices=sorted(GEOMETRY))
    p.add_argument("--model-filter", default="EnsRNA VkD+KD",
                   help="substring matched against the run table's `configuration` column")
    p.add_argument("--seed", default=None, help="comma-separated seeds (default: all)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--batch-size", type=int, default=None,
                   help="override all splits (default: configured training batch size, 128 for val/test). "
                        "Changing padding can change CNN matrices.")
    p.add_argument("--num-workers", type=int, default=0,
                   help="must be 0 -- collate_fn is an unpicklable closure")
    p.add_argument("--dry-run", action="store_true",
                   help="run --limit-batches batches per split and write nothing")
    p.add_argument("--limit-batches", type=int, default=3)
    p.add_argument("--check", action="store_true",
                   help="run the fidelity gates against the run's own predictions "
                        "and any published PWM")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-fast-first-layer", dest="fast_first_layer",
                   action="store_false",
                   help="keep ExplaiNN's repeat+grouped first conv instead of the "
                        "algebraically identical plain conv (~35x slower)")
    p.add_argument("--exact-model", action="store_true",
                   help="match the run table's `configuration` column exactly instead of "
                        "by substring (loss tokens nest -- see select_runs)")
    p.add_argument("--force", action="store_true",
                   help="write the npz even if a fidelity gate hard-FAILs")
    p.add_argument("--embeddings", action="store_true",
                   help="also write the per-split embeddings (not needed for motifs)")
    p.add_argument("--run-dir", default=None, help="extract ONE run: its directory")
    p.add_argument("--out", default=None, help="with --run-dir: the npz to write")
    p.add_argument("--paper", action="store_true", help="extract all distinct Figure 3 runs")
    args = p.parse_args()
    if args.paper:
        if args.run_dir or args.out or args.batch_size or args.force:
            p.error("--paper uses the deposited run selection, batch sizes and output layout")
        extract_paper(args)
        return
    if args.run_dir:
        if not args.out:
            p.error("--run-dir needs --out")
        run_dir = Path(args.run_dir)
        cfg = load_run_config(run_dir)
        student = str(cfg.model.name)
        row = {"student": student, "task": str(cfg.task.dataset_sname),
               "seed": int(cfg.model.seed), "_run_dir": run_dir, "_out": args.out}
        GenomicDataModule, model_classes = load_biod()
        device = pick_device(args.device)
        print(f"device={device}  torch={torch.__version__}  run_dir={run_dir}")
        process_run(row, args, device, GenomicDataModule, model_classes, {})
        return

    all_tasks = ["ncRNA", "Enhancers", "OCR", "APA", "Subcell", "MRL"]
    tasks = all_tasks if args.task == "all" else [t.strip() for t in args.task.split(",")]
    seeds = None if args.seed is None else {int(s) for s in args.seed.split(",")}

    device = pick_device(args.device)
    if not args.dry_run:
        paths.ensure_outs()
    GenomicDataModule, model_classes = load_biod()
    print(f"device={device}  torch={torch.__version__}")
    print(paths.describe())

    dm_cache: dict = {}
    for task in tasks:
        runs = runtable.select_runs(args.student, task, args.model_filter, paths.RESULTS,
                                    exact=args.exact_model)
        if seeds is not None and not runs.empty:
            runs = runs[runs["seed"].isin(seeds)]
        if runs.empty:
            print(f"{task}: NO RUNS match '{args.model_filter}' -- skipping")
            continue
        print(f"{task}: {len(runs)} run(s)")
        for _, row in runs.iterrows():
            process_run(row, args, device, GenomicDataModule, model_classes, dm_cache)


if __name__ == "__main__":
    main()
