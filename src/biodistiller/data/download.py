from __future__ import annotations

import argparse

from biodistiller import paths
from biodistiller.data.process import (
    download_beacon_datasets,
    process_genomic_benchmarks,
    process_subcellular_localization,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the ordered dataset splits for the student runs."
    )
    parser.add_argument(
        "--beacon-only",
        action="store_true",
        help="Only download and process BEACON datasets.",
    )
    parser.add_argument(
        "--subcell-only",
        action="store_true",
        help="Only build SubcellularLocalization from DeepLocRNA FASTA.",
    )
    parser.add_argument(
        "--genomic-only",
        action="store_true",
        help="Only download and process Genomic Benchmarks datasets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and reprocess even if outputs already exist.",
    )
    return parser.parse_args()


def selected_sections(args: argparse.Namespace) -> tuple[bool, bool, bool]:
    only_flags = (args.beacon_only, args.subcell_only, args.genomic_only)
    if any(only_flags):
        return args.beacon_only, args.subcell_only, args.genomic_only
    return True, True, True


def main() -> None:
    args = parse_args()
    run_beacon, run_subcell, run_genomic = selected_sections(args)

    data_root = paths.DATA_ROOT
    data_root.mkdir(parents=True, exist_ok=True)
    print(f"Data root: {data_root}")

    if run_beacon:
        print("\n=== BEACON ===")
        download_beacon_datasets(data_root, force=args.force)

    if run_subcell:
        print("\n=== SubcellularLocalization ===")
        process_subcellular_localization(data_root, force=args.force)

    if run_genomic:
        print("\n=== Genomic Benchmarks ===")
        process_genomic_benchmarks(data_root, force=args.force)


if __name__ == "__main__":
    main()
