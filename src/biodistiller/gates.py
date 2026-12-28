"""Verify predictions from a student checkpoint or compare two ACGT matrices."""
import argparse
import sys
from pathlib import Path

import pandas as pd

HEADER = "gate\titem\tstatus\tdetail\n"


def write_rows(out: Path, rows: list[tuple[str, str, str, str]]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write(HEADER)
        for r in rows:
            f.write("\t".join(str(x).replace("\t", " ").replace("\n", " ") for x in r) + "\n")
    bad = [r for r in rows if r[2] == "FAIL"]
    for r in bad:
        print(f"FAIL {r[0]} {r[1]}: {r[3]}", file=sys.stderr)
    print(f"{out}: {len(rows)} rows, {len(bad)} FAIL")


def cmd_logits(a) -> None:
    from functools import partial

    import torch
    from torch.utils.data import DataLoader

    from biodistiller.pwm import extract as ex
    run_dir = Path(a.run_dir)
    cfg = ex.load_run_config(run_dir)
    GenomicDataModule, model_classes = ex.load_biod()
    dm = GenomicDataModule(cfg.task).setup()
    model = ex.build_model(model_classes, cfg.model)
    ex.load_weights(model, run_dir)
    device = ex.pick_device(a.device)
    model = model.to(device)
    loader = DataLoader(dm.ds_splits["test"], batch_size=a.batch_size, shuffle=False,
                        collate_fn=partial(dm.collate_fn, train_split=False))
    out = []
    with torch.no_grad():
        for b in loader:
            x = b["seq"].to(device)
            out.append(model(x)[0].float().cpu().reshape(x.shape[0], -1))
    verdict = ex.gate_logits(cfg, torch.cat(out), run_dir)
    item = f"{cfg.model.name}/{cfg.task.dataset_sname}/{ex.model_name_for(cfg, cfg.model.seed)}"
    write_rows(a.out, [("predictions", item, verdict.split()[0], verdict)])
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    logits = sub.add_parser("logits")
    logits.add_argument("--run-dir", type=Path, required=True)
    logits.add_argument("--device", default="cpu")
    logits.add_argument("--batch-size", type=int, default=128)
    matrix = sub.add_parser("pwm")
    matrix.add_argument("--regenerated", type=Path, required=True)
    matrix.add_argument("--published", type=Path, required=True)
    for child in (logits, matrix):
        child.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "logits":
        status = cmd_logits(args)
    else:
        from biodistiller.pwm.extract import gate_published_pwm
        from biodistiller.pwm.io import read_pwm
        new = read_pwm(args.regenerated)
        status = gate_published_pwm(new.pwm, new.n_windows, "", "", "", ref_path=args.published)
        write_rows(args.out, [("PWM", args.regenerated.name, status.split()[0], status)])
    if not status.startswith("PASS"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
