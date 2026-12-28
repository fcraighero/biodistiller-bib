# Hydra config tree (student training)

`python -m biodistiller.train.launch` is the way to train a student. It turns a few named flags
into the overrides below and starts `biodistiller.train.runner`, the Hydra entry point that reads
this tree. Add `--dry-run` to print the runner command; it runs and writes nothing.

```bash
python -m biodistiller.train.launch --task ncRNA
python -m biodistiller.train.launch --task MRL --teacher rnafm --loss RKDDA_KD
```

## Launch flags

| flag | default | overrides |
|---|---|---|
| `--task` | required | `task=<task>` and the sequence settings below |
| `--student` | `cnn` | `model=baselinecnn` for `cnn`, `model=explainn` for `explainn` |
| `--teacher` | none (baseline) | `kd.fm_names=[<teacher>_<seed>_1]` |
| `--loss` | `KD` | `+kdist@kd.losses.<term>=<term>` for each term; used only with `--teacher` |
| `--seed` | `42` | `seed=<seed>` |
| `--epochs` | `100` | `trainer.max_epochs=<epochs>` |
| `--out` | `<BIOD_OUTS>/trained/<student>/<task>/<arm>_<seed>_<epochs>epochs` | `hydra.run.dir=<out>` |

`<arm>` is `baseline` or `<teacher>_<loss>`. `--help` lists the accepted values.

| `--loss` | terms (`kdist/`) |
|---|---|
| `KD` | `kd` |
| `cosKD` | `coskd` |
| `cosKD_KD` | `coskd`, `kd` |
| `RKDDA` | `rkd_da` |
| `RKDDA_KD` | `rkd_da`, `kd` |
| `VkD` | `vkd` |
| `VkD_KD` | `vkd`, `kd` |

## Sequence settings

For all tasks, the launcher sets `task.min_length` to 100 for `cnn` and 1022 for `explainn`.
APA also gets `task.label_name=label`.

## Training length

The cosine learning-rate schedule spans `--epochs`, so a short run still anneals fully. Early
stopping (patience 20) can end a run sooner. To give the schedule a different length, call the
runner directly and set `trainer.lr_t_max`.

## Paths

Launch reads datasets from `BIOD_DATA_ROOT` (default `data/datasets`) and teacher outputs from
`BIOD_FM_PREDICTION_ROOT` (default `data/teacher_outputs`), and checks the splits against
`deposit/splits.json`. Runs and the dataset cache go under `BIOD_OUTS` (default `outs`).
