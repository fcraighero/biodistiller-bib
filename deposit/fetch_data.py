"""Install verified figure inputs or student checkpoints under data/."""
import argparse
import hashlib
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import yaml

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")


def install(root, name, data):
    path = root / name
    if path.resolve() != path or not path.is_relative_to(root) or Path(name).is_absolute():
        raise ValueError(f"Unsafe path: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Local file differs: {path}")
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "file"
        staged.write_bytes(data)
        path.hardlink_to(staged)


def unpack(path, root, members=None):
    pending = set(members or {})
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            if members is not None and entry.name not in members:
                continue
            if entry.isdir() and members is None:
                continue
            if not entry.isfile():
                raise ValueError(f"Unsafe member: {entry.name}")
            data = archive.extractfile(entry).read()
            name = entry.name
            if members is not None:
                pending.remove(name)
                if hashlib.sha256(data).hexdigest() != members[name]:
                    raise ValueError(f"Checksum mismatch: {name}")
                name = Path(name).name
            install(root, name, data)
    if pending:
        raise ValueError(f"Missing members: {sorted(pending)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["figures", "checkpoints"], nargs="?", default="figures")
    parser.add_argument("--from-dir", type=Path, help="Read downloads from a local directory")
    args = parser.parse_args(argv)
    manifest = yaml.safe_load((ROOT / "deposit/manifest.yaml").read_text())
    record = manifest["zenodo"][args.target]
    if not record and not args.from_dir:
        parser.error("Zenodo record pending. Supply --from-dir.")

    with TemporaryDirectory() as tmp:
        def fetch(url, digest):
            name = Path(url).name
            path = (args.from_dir or Path(tmp)) / name
            print(name, flush=True)
            if not args.from_dir:
                urlretrieve(url, path)
            verify(path, digest)
            return path

        base = f"https://zenodo.org/records/{record}/files"
        if args.target == "checkpoints":
            for name, digest in manifest["checkpoints"].items():
                unpack(fetch(f"{base}/{name}", digest), ROOT / "data/student_runs")
            return

        for name, item in manifest["figures"].items():
            unpack(fetch(f"{base}/{name}", item["sha256"]), ROOT / item["to"])
        root = ROOT / "data/analysis/meme"
        for url, digest in manifest["motifs"].items():
            install(root, Path(url).name, fetch(url, digest).read_bytes())
        meme = manifest["meme"]
        unpack(fetch(meme["url"], meme["sha256"]), root, meme["members"])


if __name__ == "__main__":
    main()
