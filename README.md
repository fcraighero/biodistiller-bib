# BIO-Distiller

Code and data for **Benchmarking Knowledge Distillation from Biological Foundation Models into Task-specific Sequence Models**
by Mohan Vamsi Nallapareddy, Maria Boulougouri, Pierre Vandergheynst and Francesco Craighero.

BIO-Distiller benchmarks how well compact CNN and ExplaiNN students learn from
biological foundation models and their ensembles across six DNA and RNA prediction tasks.

[Quick start](#quick-start) · [Figure reproduction](#reproduce-the-figures) · [Data availability](#data-availability) · [Citation](#citation)

## Reproducibility

| Goal | Inputs |
|---|---|
| [Reproduce the figures](#reproduce-the-figures) | Figure archives and four motif databases |
| [Train a baseline](#train-a-student) | Dataset splits for the selected task |
| [Train a distilled student](#train-a-student) | Dataset splits and teacher outputs (on request) |
| [Recompute position weight matrices (PWMs)](#extract-pwms-from-checkpoints) | Figure inputs, dataset splits and 215 student checkpoints |

None of these workflows requires training the [teacher models](teachers/README.md).

## Installation

Run the commands from the repository root in Bash or Zsh. The [Pixi](https://pixi.sh)
lockfile covers Linux x86-64 and Apple Silicon macOS. Figure generation runs on CPU.

```bash
pixi install --locked -e figures
pixi shell -e figures
```

Alternatively, in a Python 3.10 environment, run `python -m pip install -e '.[figures]'`.

## Quick start

Reproduce Figure 1 without training models or running motif annotation.
Zenodo publication is pending. Place the [figure inputs](#data-availability)
in `downloads/` before running these commands.

```bash
python deposit/fetch_data.py --from-dir downloads
mkdir -p outs/tables && cp data/tables/*.csv outs/tables/
python -m biodistiller.figures.paper_figures all figure1 --no-pwm
```

Open `outs/figures/paper/figure1.png`. To generate all figures that skip motif
annotation, omit `figure1` from the last command.

## Reproduce the figures

After the first two quick-start commands, annotate the 215 PWMs with Tomtom,
compute the per-task and pooled comparisons and motif tables, and render the figures.
Annotation resumes from completed matrices.

```bash
python -m biodistiller.analysis.annotate_pwms --all
(set -e; for m in control_stats motif_counts motif_nonredundant motif_windows_fig3 filter_stats_per_run; do
  python -m biodistiller.analysis."$m"
done)
python -m biodistiller.figures.paper_figures all
```

The paper figures are **1–3, S1–S5, S9 and S10**. Figures S6–S8 and the graphical
abstract are outside this workflow. Find PDF, SVG, PNG and EPS files in
`outs/figures/paper/` and the plotting tables in `outs/figures/data/`.

## Training inputs

Download and verify the six datasets for student training or PWM extraction.

```bash
python -m biodistiller.data.download
python -m biodistiller.data.splits
```

For distillation, request `fm_preds_{task}.tar.gz` from the authors and extract
it under `data/teacher_outputs/`.
The predictions follow filtered CSV order and lack sequence IDs for independent alignment.

## Train a student

The first example trains a baseline. The other two require teacher outputs.

```bash
python -m biodistiller.train.launch --task ncRNA
python -m biodistiller.train.launch --task MRL --teacher rnafm --loss RKDDA_KD
python -m biodistiller.train.launch --student explainn --task Subcell \
    --teacher EnsRNA --loss KD --seed 1
```

Runs use early stopping and a default cap of 100 epochs. Results go to `outs/trained/`.
Use `--help` for options or `--dry-run` to preview a [training configuration](src/biodistiller/config/README.md).

## Extract PWMs from checkpoints

Complete the first two quick-start commands and prepare the [dataset splits](#training-inputs).
Place the 12 checkpoint archives in `downloads/`. Use `--device cpu` without CUDA.

```bash
python deposit/fetch_data.py checkpoints --from-dir downloads
python -m biodistiller.pwm.extract --paper --device cuda --check
export BIOD_PWMS=outs/pwms
```

Continue with [figure reproduction](#reproduce-the-figures) in the same shell.

## Data availability

- **Figure inputs** — the five archives under `figures` in the [manifest](deposit/manifest.yaml),
  the JASPAR and HOCOMOCO files under `motifs`, and `motif_databases.12.26.tgz` for miRBase and CISBP-RNA.
- **Checkpoints** — the 12 archives under `checkpoints` contain student weights, model and task
  settings, and test predictions for the 215 runs used in motif analysis.
- **On request** — teacher outputs and the remaining student runs.

The fetcher checks SHA-256 before installation. Prediction files include test labels.

## Citation

Nallapareddy MV, Boulougouri M, Vandergheynst P, Craighero F.
*Benchmarking Knowledge Distillation from Biological Foundation Models into Task-specific Sequence Models.*

## License

[MIT](LICENSE) for code and [CC BY 4.0](LICENSE-DATA) for author-provided data.
Genomic Benchmarks, DeepLocRNA, BEACON and the upstream motif databases retain their own licenses.
