"""Verify the exact ordered CSV inputs used to prepare the paper artifacts."""
import hashlib
import json
from pathlib import Path


def verify_splits(root, manifest, dataset=None, modality=None):
    records = json.loads(Path(manifest).read_text())
    checked = 0
    for name, record in records.items():
        folder, kind, split = Path(name).parts
        if dataset and folder != dataset or modality and kind != modality:
            continue
        path = Path(root) / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"{path}: split checksum mismatch. Check dataset version and row order.")
        checked += 1
    if not checked or (dataset and modality and checked != 3):
        raise ValueError(f"Incomplete split manifest for {dataset}/{modality}")
    return checked


if __name__ == "__main__":
    from biodistiller import paths
    n = verify_splits(paths.DATA_ROOT, paths.ROOT / "deposit/splits.json")
    print(f"Verified {n} dataset files.")
