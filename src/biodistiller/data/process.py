from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from biodistiller import paths

SPLIT_FILENAMES = ("train.csv", "val.csv", "test.csv")
BEACON_DATASETS = ("Isoform", "MeanRibosomeLoading", "NoncodingRNAFamily")
# Per-dataset Drive folders (parent folder exceeds gdown's 50-file limit).
BEACON_DRIVE_FOLDERS = {
    "Isoform": "1NcEJZ_9C22R-XZT1ZMkTtYOiI0ik0jOj",
    "MeanRibosomeLoading": "1pZofUHEAbG042qt_a1Sd5jdn0vWG79vY",
    "NoncodingRNAFamily": "1YW4MAQiYkcA-7b875rc-e6ZTTRJ8gKDQ",
}
GENOMIC_BENCHMARKS = {
    "human_enhancers_ensembl": "HumanEnhancersEnsembl",
    "human_ocr_ensembl": "HumanOCREnsembl",
}

SUBCELL_MAX_SEQ_LEN = 1024
SUBCELL_SEED = 42
SUBCELL_TEST_N = 514
SUBCELL_VAL_N = 463

DNA_CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def rna_to_dna_sequence(sequence: object) -> str:
    return str(sequence).translate(str.maketrans({"U": "T", "u": "t"}))


def dna_to_protein(seq: str) -> str:
    seq = str(seq).upper().replace("U", "T")
    seq = seq[: len(seq) - (len(seq) % 3)]
    if len(seq) < 3:
        return "X"
    protein = []
    for i in range(0, len(seq), 3):
        codon = seq[i : i + 3]
        amino_acid = DNA_CODON_TABLE.get(codon, "X")
        if amino_acid == "*":
            amino_acid = "X"
        protein.append(amino_acid)
    return "".join(protein)


def normalize_split_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "sequence" in out.columns and "seq" not in out.columns:
        out = out.rename(columns={"sequence": "seq"})
    if "proximal_isoform_proportion" in out.columns and "label" not in out.columns:
        out = out.rename(columns={"proximal_isoform_proportion": "label"})
    if "seq" not in out.columns:
        raise ValueError("Split CSV must contain a 'seq' or 'sequence' column.")
    if "label" not in out.columns:
        raise ValueError("Split CSV must contain a 'label' or task label column.")
    return out[["seq", "label"]]


def normalize_modality_dir(modality_dir: Path) -> None:
    for split_name in SPLIT_FILENAMES:
        split_path = modality_dir / split_name
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split file: {split_path}")
        df = normalize_split_df(pd.read_csv(split_path))
        df.to_csv(split_path, index=False)


def remove_split_leakage(modality_dir: Path) -> None:
    train_path = modality_dir / "train.csv"
    val_path = modality_dir / "val.csv"
    test_path = modality_dir / "test.csv"

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)

    df_train = df_train.drop_duplicates(subset=["seq"])
    df_val = df_val.drop_duplicates(subset=["seq"])
    df_test = df_test.drop_duplicates(subset=["seq"])

    df_train = df_train[~df_train["seq"].isin(df_val["seq"])]
    df_train = df_train[~df_train["seq"].isin(df_test["seq"])]
    df_val = df_val[~df_val["seq"].isin(df_test["seq"])]

    train_seqs = set(df_train["seq"])
    val_seqs = set(df_val["seq"])
    test_seqs = set(df_test["seq"])
    assert not train_seqs & val_seqs
    assert not train_seqs & test_seqs
    assert not val_seqs & test_seqs
    assert len(df_train) == len(train_seqs)
    assert len(df_val) == len(val_seqs)
    assert len(df_test) == len(test_seqs)

    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_test.to_csv(test_path, index=False)


def process_beacon_dataset(dataset_root: Path) -> None:
    """BEACON student inputs use the same T-encoded strings for both modalities."""
    dna = dataset_root / "dna"
    normalize_modality_dir(dna)
    if dataset_root.name == "NoncodingRNAFamily":
        remove_split_leakage(dna)
    rna = dataset_root / "rna"
    rna.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_FILENAMES:
        shutil.copyfile(dna / split, rna / split)


def dataset_outputs_complete(dataset_root: Path) -> bool:
    for modality in ("dna", "rna"):
        modality_dir = dataset_root / modality
        if not all((modality_dir / split_name).exists() for split_name in SPLIT_FILENAMES):
            return False
    return True


def print_dataset_summary(dataset_root: Path) -> None:
    print(f"\n{dataset_root.name}:")
    for modality in ("dna", "rna", "protein"):
        modality_dir = dataset_root / modality
        if not modality_dir.exists():
            continue
        counts = {}
        for split_name in SPLIT_FILENAMES:
            split_path = modality_dir / split_name
            if split_path.exists():
                counts[split_path.stem] = len(pd.read_csv(split_path))
        print(f"  {modality}: {counts}")


def _looks_like_fasta(path: Path) -> bool:
    with path.open() as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            return stripped.startswith(">") or stripped.startswith(";")
    return False


def download_fasta(url: str, dest: Path, label: str, force: bool = False) -> Path:
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        if _looks_like_fasta(dest):
            print(f"[skip] {label} FASTA already present: {dest}")
            return dest
        print(f"[warn] {dest} exists but is not valid FASTA; re-downloading")

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {label} FASTA...")
    print(f"  from {url}")
    print(f"  to   {dest}")

    try:
        with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    if not _looks_like_fasta(tmp):
        tmp.unlink()
        raise ValueError(f"Downloaded file does not look like FASTA: {tmp}")

    shutil.move(tmp, dest)
    print(f"[ok] Saved {label} FASTA ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _record_from_header(header: str, seq: str) -> dict[str, str]:
    label = header.split(",")[0]
    rna_category = ""
    if "RNA_category:" in header:
        rna_category = header.split("RNA_category:")[1].split(",")[0]
    return {
        "label": label,
        "seq": seq.upper(),
        "rna_category": rna_category,
    }


def parse_deeplocrna_fasta(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"FASTA not found: {path}")

    records: list[dict[str, str]] = []
    header: str | None = None
    seq_parts: list[str] = []

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append(_record_from_header(header, "".join(seq_parts)))
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)

    if header is not None:
        records.append(_record_from_header(header, "".join(seq_parts)))

    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    return pd.DataFrame(records)


def filter_subcell_by_length(df: pd.DataFrame, max_len: int = SUBCELL_MAX_SEQ_LEN) -> pd.DataFrame:
    df = df.copy()
    df["seq_len"] = df["seq"].str.len()
    return df[df["seq_len"] <= max_len].drop(columns="seq_len").reset_index(drop=True)


def split_subcell_dataset(df: pd.DataFrame, seed: int = SUBCELL_SEED) -> dict[str, pd.DataFrame]:
    expected_train = 4159
    if len(df) != SUBCELL_TEST_N + SUBCELL_VAL_N + expected_train:
        test_size = SUBCELL_TEST_N / len(df)
        rest, test_df = train_test_split(df, test_size=test_size, random_state=seed)
        val_size = SUBCELL_VAL_N / len(rest)
        train_df, val_df = train_test_split(rest, test_size=val_size, random_state=seed)
    else:
        rest, test_df = train_test_split(
            df, test_size=SUBCELL_TEST_N / len(df), random_state=seed
        )
        train_df, val_df = train_test_split(
            rest, test_size=SUBCELL_VAL_N / len(rest), random_state=seed
        )
    return {"train": train_df, "val": val_df, "test": test_df}


def format_subcell_rna_sequence(seq: str, rna_category: str) -> str:
    if rna_category == "miRNA":
        return seq.upper().replace("T", "U")
    return seq.upper()


def format_subcell_label(label: str) -> str:
    return f"'{label}'"


def to_subcell_rna_csv(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "seq": [
                format_subcell_rna_sequence(seq, category)
                for seq, category in zip(df["seq"], df["rna_category"])
            ],
            "label": [format_subcell_label(label) for label in df["label"]],
        }
    )


def to_subcell_dna_csv(rna_df: pd.DataFrame) -> pd.DataFrame:
    out = rna_df.copy()
    out["seq"] = out["seq"].map(rna_to_dna_sequence)
    return out


def to_subcell_protein_csv(rna_df: pd.DataFrame) -> pd.DataFrame:
    out = rna_df.copy()
    out["seq"] = out["seq"].map(dna_to_protein)
    return out


def write_subcell_splits(splits: dict[str, pd.DataFrame], output_root: Path) -> None:
    for modality in ("rna", "dna", "protein"):
        (output_root / modality).mkdir(parents=True, exist_ok=True)

    for split_name, raw_df in splits.items():
        rna_df = to_subcell_rna_csv(raw_df)
        rna_df.to_csv(output_root / "rna" / f"{split_name}.csv", index=False)
        to_subcell_dna_csv(rna_df).to_csv(output_root / "dna" / f"{split_name}.csv", index=False)
        to_subcell_protein_csv(rna_df).to_csv(
            output_root / "protein" / f"{split_name}.csv", index=False
        )


def process_subcellular_localization(data_root: Path, force: bool = False) -> None:
    dataset_root = data_root / "SubcellularLocalization"
    if dataset_outputs_complete(dataset_root) and not force:
        print("[skip] SubcellularLocalization outputs already present")
        return

    staging_dir = data_root / ".staging" / "subcell"
    staging_dir.mkdir(parents=True, exist_ok=True)
    record = source_record("subcell")
    fasta_path = staging_dir / Path(record["url"]).name
    download_fasta(record["url"], fasta_path, "human filtermilnc", force=force)

    print(f"Reading {fasta_path}")
    verify_source(fasta_path, record)
    df = parse_deeplocrna_fasta(fasta_path)
    print(f"Loaded {len(df)} FASTA records")
    df = filter_subcell_by_length(df)
    print(f"After length <= {SUBCELL_MAX_SEQ_LEN}: {len(df)} records")

    splits = split_subcell_dataset(df)
    for name, part in splits.items():
        print(f"  {name}: {len(part)}")

    write_subcell_splits(splits, dataset_root)
    print_dataset_summary(dataset_root)


def source_record(name: str) -> dict:
    manifest = yaml.safe_load((paths.ROOT / "deposit/manifest.yaml").read_text())
    return manifest["datasets"][name]


def verify_source(path: Path, record: dict) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"{path}: source checksum mismatch")


def benchmark_rows(archive, package: str, split: str, indices) -> pd.DataFrame:
    """The paper split indices address files sorted by their full ZIP member paths."""
    members = sorted(name for name in archive.namelist()
                     if name.startswith(f"{package}/{split}/") and not name.endswith("/"))
    labels = sorted({Path(name).parent.name for name in members})
    if len(labels) != 2 or indices.min() < 0 or indices.max() >= len(members):
        raise ValueError(f"Invalid source members or split indices for {package}/{split}")
    rows = []
    for i in indices:
        member = members[i]
        rows.append((archive.read(member).decode().strip(), labels.index(Path(member).parent.name)))
    return pd.DataFrame(rows, columns=["seq", "label"])


def process_genomic_benchmarks(data_root: Path, force: bool = False) -> None:
    stage = data_root / ".staging"
    stage.mkdir(parents=True, exist_ok=True)
    with np.load(paths.ROOT / "deposit/split_indices.npz", allow_pickle=False) as indices:
        for package, dataset in GENOMIC_BENCHMARKS.items():
            dest = data_root / dataset / "dna"
            dest.mkdir(parents=True, exist_ok=True)
            if not force and all((dest / name).is_file() for name in SPLIT_FILENAMES):
                continue
            record = source_record(package)
            path = stage / f"{package}_v0.zip"
            if force or not path.is_file():
                tmp = path.with_suffix(".part")
                urllib.request.urlretrieve(record["url"], tmp)
                verify_source(tmp, record)
                tmp.replace(path)
            else:
                verify_source(path, record)
            with zipfile.ZipFile(path) as archive:
                for split in ("train", "val", "test"):
                    ids = indices[f"{dataset}_{split}"]
                    source = "test" if split == "test" else "train"
                    benchmark_rows(archive, package, source, ids).to_csv(
                        dest / f"{split}.csv", index=False)
            print_dataset_summary(data_root / dataset)


def find_beacon_source_dir(staging_dir: Path, dataset_name: str) -> Path:
    candidates: list[Path] = []
    for path in staging_dir.rglob(dataset_name):
        if not path.is_dir():
            continue
        if (path / "train.csv").exists():
            candidates.append(path)
        elif (path / "dna" / "train.csv").exists():
            candidates.append(path / "dna")

    if not candidates:
        raise FileNotFoundError(
            f"Could not find BEACON dataset `{dataset_name}` under {staging_dir}"
        )
    return min(candidates, key=lambda path: len(path.parts))


def install_beacon_dataset(staging_dir: Path, dataset_name: str, dest_dna_dir: Path) -> None:
    source_dir = find_beacon_source_dir(staging_dir, dataset_name)
    dest_dna_dir.mkdir(parents=True, exist_ok=True)
    for split_name in SPLIT_FILENAMES:
        shutil.copy2(source_dir / split_name, dest_dna_dir / split_name)


def download_beacon_datasets(
    data_root: Path,
    force: bool = False,
    datasets: tuple[str, ...] | None = None,
) -> None:
    dataset_names = datasets or BEACON_DATASETS
    unknown = set(dataset_names) - set(BEACON_DRIVE_FOLDERS)
    if unknown:
        raise ValueError(f"Unknown BEACON datasets: {sorted(unknown)}")

    pending = [
        name
        for name in dataset_names
        if force or not dataset_outputs_complete(data_root / name)
    ]
    if not pending:
        print("[skip] All BEACON datasets already present")
        return

    try:
        import gdown
    except ImportError as exc:
        raise ImportError(
            "gdown is required for BEACON downloads. Install with: pip install gdown"
        ) from exc

    staging_dir = data_root / ".staging" / "beacon_drive"
    staging_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name in pending:
        folder_id = BEACON_DRIVE_FOLDERS[dataset_name]
        dataset_staging = staging_dir / dataset_name

        folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
        if force or not all((dataset_staging / f).exists() for f in SPLIT_FILENAMES):
            print(f"Downloading {dataset_name} to {dataset_staging}...")
            gdown.download_folder(url=folder_url, output=str(dataset_staging), quiet=False)

        print(f"Installing {dataset_name}...")
        dataset_root = data_root / dataset_name
        install_beacon_dataset(staging_dir, dataset_name, dataset_root / "dna")
        process_beacon_dataset(dataset_root)
        print_dataset_summary(dataset_root)
