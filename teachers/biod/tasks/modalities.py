from __future__ import annotations

from pathlib import Path

import pandas as pd


SPLIT_FILENAMES = ("train.csv", "val.csv", "test.csv")


def dna_to_rna_sequence(sequence: object) -> str:
    return str(sequence).translate(str.maketrans({"T": "U", "t": "u"}))


def generate_rna_modality(dataset_root: str | Path, overwrite: bool = False) -> Path:
    """Materialize an RNA modality folder from a dataset's DNA split CSVs."""
    dataset_root = Path(dataset_root)
    dna_root = dataset_root / "dna"
    rna_root = dataset_root / "rna"

    if not dna_root.exists():
        raise FileNotFoundError(f"Cannot generate RNA modality because {dna_root} does not exist.")

    rna_root.mkdir(parents=True, exist_ok=True)
    for split_filename in SPLIT_FILENAMES:
        source_path = dna_root / split_filename
        target_path = rna_root / split_filename
        if not source_path.exists():
            raise FileNotFoundError(f"Cannot generate RNA modality because {source_path} does not exist.")
        if target_path.exists() and not overwrite:
            continue

        split_df = pd.read_csv(source_path)
        if "seq" in split_df:
            source_column = "seq"
        elif "sequence" in split_df:
            source_column = "sequence"
        else:
            raise ValueError(f"{source_path} must contain a 'seq' or 'sequence' column.")

        split_df["seq"] = split_df[source_column].map(dna_to_rna_sequence)
        split_df.to_csv(target_path, index=False)

    return rna_root
