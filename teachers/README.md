# Teacher models and ensembles

This directory contains the foundation-model and ensemble code. The figure and
checkpoint workflows use the tables, PWMs and student runs. They do
not run teacher training. For student distillation, request the teacher outputs
described in the [training instructions](../README.md#training-inputs).

The teacher package is named `biod` and uses Hydra configurations in
`teachers/config/`. Running it requires the model weights, a GPU and access to
Hugging Face. These example commands are outside the tested reproduction workflow.
Run them from the repository root in the `full` Pixi environment.

```bash
export PYTHONPATH="$PWD/teachers${PYTHONPATH:+:$PYTHONPATH}"
export BIOD_DATA_ROOT="$PWD/data/datasets"
export BIOD_FM_PREDICTION_ROOT="$PWD/outs/fm_predictions"
python -m biod.teachers.fm task=ncRNA fm=utrlmteel seed=42 finetuned=1
# Run the ensemble after producing all of its member predictions.
python -m biod.ensembles.stage task=ncRNA ensemble=EnsRNA seed=42 finetuned=1
```

The teacher scripts write predictions under
`$BIOD_FM_PREDICTION_ROOT/{task}/{model}_{split}_{seed}_{finetuned}.npz`.
