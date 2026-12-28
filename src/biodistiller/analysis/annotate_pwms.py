"""Annotate student PWMs against the task motif libraries with Tomtom.

Each run writes four tables and then a completion marker with the SHA-256 of its
inputs and outputs. A run is skipped only while all of those hashes still match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from memelite.io import read_meme
from memelite.tomtom import tomtom

from biodistiller import paths
from biodistiller.pwm import io as pwm_io
from biodistiller.runtable import FIG3_ARMS, SEEDS, STUDENTS, TASKS, resolve

Q_THRESHOLD = 0.05
TOP_N = 5


def load_query_pwms(pwm_file: str | Path, names: dict | None = None) -> dict:
    """Return column-normalised query matrices by filter."""
    pwm = pwm_io.read_pwm(pwm_file).pwm.astype(np.float64)
    pwm = pwm.swapaxes(1, 2)
    if pwm.ndim != 3 or pwm.shape[1] != 4:
        raise ValueError(f"Expected shape (N, 4, W), got {pwm.shape}")

    if names is None:
        names = {i: i for i in range(len(pwm))}

    queries: dict = {}
    for i in range(len(pwm)):
        w = pwm[i]
        if np.allclose(w, 0.25) or np.sum(w) == 0:
            continue
        col_sums = np.sum(w, axis=0)
        informative = np.where(col_sums > 0)[0]
        if len(informative) == 0:
            continue
        trimmed = w[:, informative].copy()
        trimmed = np.maximum(trimmed, 1e-4)
        trimmed = trimmed / trimmed.sum(axis=0, keepdims=True)
        queries[names[i]] = trimmed

    return queries


def target_libraries(task: str) -> list[Path]:
    """Motif library files for a task, in loading order. Sizes differ ~27x across tasks."""
    key = (task or "").strip().lower()
    if key == "mrl":
        names = ["Ray2013_rbp_Homo_sapiens.meme", "Homo_sapiens_hsa.meme"]
    elif key in {"apa", "subcell", "ncrna"}:
        names = ["Ray2013_rbp_Homo_sapiens.meme"]
    else:
        names = ["JASPAR2024_CORE_vertebrates_non-redundant_pfms_meme.txt",
                 "HOCOMOCOv11_core_HUMAN_mono_meme_format.meme"]
    return [paths.MEME / name for name in names]


def load_target_memes(task: str) -> dict:
    """Target motifs for a task by name."""
    targets: dict = {}
    for library in target_libraries(task):
        targets.update(read_meme(str(library)))
    return targets


def bh_correction(pvalues: np.ndarray) -> np.ndarray:
    n = len(pvalues)
    if n == 0:
        return np.array([])
    sorted_idx = np.argsort(pvalues)
    sorted_pv = np.asarray(pvalues)[sorted_idx]
    qvalues = np.zeros(n)
    cummin = 1.0
    for i in range(n - 1, -1, -1):
        q = sorted_pv[i] * n / (i + 1)
        cummin = min(cummin, q)
        qvalues[sorted_idx[i]] = min(cummin, 1.0)
    return qvalues


def run_tomtom_with_qvalues(query_dict: dict, target_dict: dict) -> pd.DataFrame:
    query_names = list(query_dict.keys())
    query_pwms = list(query_dict.values())
    target_names = list(target_dict.keys())
    target_pwms = list(target_dict.values())

    p_values, scores, offsets, overlaps, strands = tomtom(
        query_pwms,
        target_pwms,
        n_nearest=None,
        n_score_bins=100,
        n_median_bins=1000,
        n_target_bins=100,
        n_cache=100,
        reverse_complement=True,
        n_jobs=-1,
    )

    rows = []
    for qi, qname in enumerate(query_names):
        for ti, tname in enumerate(target_names):
            rows.append(
                {
                    "Query_ID": qname,
                    "Target_ID": tname,
                    "p-value": p_values[qi, ti],
                    "Score": int(scores[qi, ti]),
                    "Optimal_offset": int(offsets[qi, ti]),
                    "Overlap": int(overlaps[qi, ti]),
                    "Strand": "+-"[int(strands[qi, ti])],
                }
            )

    df = pd.DataFrame(rows)
    # BH is applied per query filter over that filter's targets only, with no
    # correction across filters or across (student, task) cells.
    df["q-value"] = 1.0
    for qname in df["Query_ID"].unique():
        mask = df["Query_ID"] == qname
        df.loc[mask, "q-value"] = bh_correction(df.loc[mask, "p-value"].values)

    return df.sort_values(["Query_ID", "q-value"]).reset_index(drop=True)


def build_annotation_tables(
    query_dict: dict,
    tomtom_qval_df: pd.DataFrame,
    q_threshold: float = Q_THRESHOLD,
    top_n: int = TOP_N,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig = tomtom_qval_df[tomtom_qval_df["q-value"] < q_threshold].copy()

    annotation: dict = {}
    for filt in sig["Query_ID"].unique():
        hits = sig[sig["Query_ID"] == filt].head(top_n)
        annotation[filt] = " / ".join(hits["Target_ID"].values)

    annotation_df = pd.DataFrame(
        [{"filter": f, "annotation": annotation.get(f, "")} for f in query_dict.keys()]
    )
    annotation_df_clean = annotation_df[annotation_df["annotation"] != ""].copy()
    annotation_df_clean = annotation_df_clean[
        ~annotation_df_clean.duplicated(subset=["annotation"])
    ]
    return annotation_df, annotation_df_clean


def minq_summary(tomtom_df: pd.DataFrame) -> pd.DataFrame:
    """Best target and number of significant targets per filter."""
    rows = []
    for filt, sub in tomtom_df.groupby("Query_ID", sort=False):
        best = sub.loc[sub["q-value"].idxmin()]
        rows.append(
            {
                "filter": filt,
                "min_q": float(best["q-value"]),
                "best_target": best["Target_ID"],
                "n_targets": len(sub),
                "n_q01": int((sub["q-value"] < 0.01).sum()),
                "n_q05": int((sub["q-value"] < 0.05).sum()),
                "n_q10": int((sub["q-value"] < 0.10).sum()),
            }
        )
    return pd.DataFrame(rows)


def matrix_path(student: str, task: str, prefix: str, seed: int) -> Path:
    return paths.PWMS / student / task / f"{prefix}_{seed}.npz"


def output_paths(student: str, task: str, prefix: str, seed: int) -> dict[str, Path]:
    run = f"{prefix}_{seed}"
    out = paths.ANNOTATIONS / student / task
    return {
        "tomtom_results": out / f"{run}_tomtom_results.tsv",
        "filter_annotations": out / f"{run}_filter_annotations.tsv",
        "filter_annotations_clean": out / f"{run}_filter_annotations_clean.tsv",
        "minq": paths.ANNOTATIONS / "qvals" / student / task / f"{run}_minq.tsv",
    }


def marker_path(student: str, task: str, prefix: str, seed: int) -> Path:
    return paths.ANNOTATIONS / student / task / f"{prefix}_{seed}_complete.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hashes(matrix: Path, task: str) -> dict[str, str]:
    return {"matrix": sha256(matrix),
            **{library.name: sha256(library) for library in target_libraries(task)}}


def write_atomic(path: Path, content: bytes) -> None:
    """Replace path in one step, so an interrupted write never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        partial.write_bytes(content)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def is_complete(marker: Path, inputs: dict[str, str], outputs: dict[str, Path]) -> bool:
    """Whether the marker matches the current inputs and all four tables on disk."""
    try:
        record = json.loads(marker.read_text())
        return record == {"inputs": inputs,
                          "outputs": {name: sha256(path) for name, path in outputs.items()}}
    except (FileNotFoundError, ValueError):
        return False


def annotate(student: str, task: str, prefix: str, seed: int, force: bool = False) -> str:
    """Annotate one matrix. Return "skipped" if its verified tables exist, else "done"."""
    label = f"{student}/{task}/{prefix}_{seed}"
    matrix = matrix_path(student, task, prefix, seed)
    outputs = output_paths(student, task, prefix, seed)
    marker = marker_path(student, task, prefix, seed)

    inputs = input_hashes(matrix, task)
    if not force and is_complete(marker, inputs, outputs):
        print(f"  skip (complete) {label}", flush=True)
        return "skipped"

    t0 = time.time()
    queries = load_query_pwms(matrix)
    targets = load_target_memes(task)
    print(f"  {label}: {len(queries)} queries x {len(targets)} targets", flush=True)

    tt = run_tomtom_with_qvalues(queries, targets)
    ann, ann_clean = build_annotation_tables(queries, tt)
    tables = {
        "tomtom_results": tt.to_csv(sep="\t", index=False),
        "filter_annotations": ann.to_csv(sep="\t", index=False),
        "filter_annotations_clean": ann_clean.to_csv(sep="\t", index=False),
        "minq": minq_summary(tt).to_csv(sep="\t", index=False, float_format="%.6g"),
    }
    if input_hashes(matrix, task) != inputs:
        raise RuntimeError(f"{label}: matrix or motif library changed during annotation")

    marker.unlink(missing_ok=True)
    hashes = {}
    for name, text in tables.items():
        content = text.encode()
        write_atomic(outputs[name], content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    record = json.dumps({"inputs": inputs, "outputs": hashes}, indent=2) + "\n"
    write_atomic(marker, record.encode())
    if not is_complete(marker, inputs, outputs):
        raise RuntimeError(f"{label}: written tables failed verification")

    print(
        f"    -> {int((ann['annotation'] != '').sum())} annotated, "
        f"{len(ann_clean)} after dedup  [{time.time() - t0:.0f}s]",
        flush=True,
    )
    return "done"


def all_runs() -> list[tuple[str, str, str, int]]:
    """The distinct matrices behind the Figure 3 arms, which share some runs."""
    columns = ["student", "task", "prefix", "seed"]
    table = resolve(list(STUDENTS), TASKS, FIG3_ARMS, SEEDS, paths.RESULTS)
    return list(table[columns].drop_duplicates().itertuples(index=False, name=None))


def require_inputs(runs: list[tuple[str, str, str, int]]) -> None:
    """Stop before any annotation if a matrix or motif library is missing."""
    needed = [matrix_path(*run) for run in runs]
    needed += [library for task in dict.fromkeys(run[1] for run in runs)
               for library in target_libraries(task)]
    missing = [str(path) for path in dict.fromkeys(needed) if not path.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} required input(s) missing:\n" + "\n".join(missing))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="annotate every Figure 3 matrix")
    ap.add_argument("--student", choices=sorted(STUDENTS))
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--prefix")
    ap.add_argument("--force", action="store_true", help="recompute verified results")
    args = ap.parse_args(argv)

    run = (args.student, args.task, args.prefix, args.seed)
    if args.all:
        if any(value is not None for value in run):
            ap.error("--all cannot be combined with --student, --task, --prefix or --seed")
        runs = all_runs()
    else:
        if any(value is None for value in run):
            ap.error("give --all, or all of --student, --task, --prefix and --seed")
        runs = [run]

    require_inputs(runs)
    status = [annotate(*item, force=args.force) for item in runs]
    print(f"{len(runs)} matrices: {status.count('done')} annotated, "
          f"{status.count('skipped')} already complete")


if __name__ == "__main__":
    main()
