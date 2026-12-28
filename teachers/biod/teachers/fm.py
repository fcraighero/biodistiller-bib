import os
import warnings

import hydra
import lightning as L
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from omegaconf import OmegaConf

from biod.tasks.modalities import generate_rna_modality
from biod.utils.artifact_schema import (artifact_filename,
                                        probabilities_from_logits,
                                        write_artifact)

from .utils import DatasetFromPandas, create_collate_fn, predictFM, trainFM

# Load environment variables
load_dotenv()

warnings.filterwarnings("ignore")

config_dir = os.path.join(os.path.dirname(__file__), '../../config')

@hydra.main(config_path=config_dir, config_name="teacher", version_base="1.1")
def main(cfg):

   OmegaConf.resolve(cfg)

   teacher_runner(cfg)


def write_prediction_artifact(
    *,
    preds_dir,
    split,
    split_df,
    fm,
    task,
    task_name,
    label_name,
    seed,
    finetuned,
    logits,
    embeddings,
):
    logits_array = np.asarray(logits)
    if logits_array.ndim == 1:
        logits_array = logits_array.reshape(-1, 1)

    embeddings_array = np.asarray(embeddings)
    if embeddings_array.ndim == 1:
        embeddings_array = embeddings_array.reshape(-1, 1)

    labels = split_df[label_name].to_numpy()
    sequence_ids = split_df.index.astype(str).to_numpy()
    output_path = os.path.join(
        preds_dir,
        artifact_filename(fm, split, seed, finetuned),
    )
    return write_artifact(
        output_path,
        sequence_ids=sequence_ids,
        split=split,
        labels=labels,
        logits=logits_array,
        probabilities=probabilities_from_logits(logits_array, task_name),
        embeddings=embeddings_array,
        model_name=fm,
        task_name=task,
        seed=seed,
        finetuned=finetuned,
    )
    
def normalize_sequence_column(df):
    if "seq" in df.columns:
        return df
    if "sequence" in df.columns:
        return df.rename(columns={"sequence": "seq"})
    raise ValueError("Dataset split must contain a 'seq' or 'sequence' column.")


def teacher_runner(cfg):

    fm = cfg.fm.name  
    task = cfg.task.dataset_sname
    seed = cfg.seed
    model_bs = cfg.model.bs
    model_max_epochs = cfg.model.max_epochs
    model_lr = cfg.model.lr
    model_accelerator = getattr(cfg.model, "accelerator", "auto")
    model_devices = getattr(cfg.model, "devices", 1)
    model_num_workers = getattr(cfg.model, "num_workers", 4)
    finetuned = cfg.finetuned
    ckpt_path = cfg.ckpt_path

    L.seed_everything(seed)

    perf_dir = os.path.join(cfg.paths.fm_performance_root, task)
    os.makedirs(perf_dir, exist_ok=True)

    lightning_dir = os.path.join(
        cfg.paths.fm_checkpoint_root,
        task,
        f"{task}_{fm}_{seed}",
    )
    os.makedirs(lightning_dir, exist_ok=True)

    preds_dir = os.path.join(cfg.paths.fm_prediction_root, task)
    os.makedirs(preds_dir, exist_ok=True)

    output_file_name = os.path.join(perf_dir, f"{task}_{fm}_{seed}_{finetuned}.txt")
    output_file = open(output_file_name, 'w')

    task_folder = os.path.join(cfg.paths.data_root, cfg.task.dataset_name, cfg.fm.modality)
    if cfg.fm.modality == "rna" and not os.path.exists(task_folder):
        task_folder = str(generate_rna_modality(os.path.join(cfg.paths.data_root, cfg.task.dataset_name)))
    y_col = cfg.task.label_name

    train_ds = normalize_sequence_column(pd.read_csv(os.path.join(task_folder, 'train.csv')))
    val_ds = normalize_sequence_column(pd.read_csv(os.path.join(task_folder, 'val.csv')))
    test_ds = normalize_sequence_column(pd.read_csv(os.path.join(task_folder, 'test.csv')))

    def process_labels_subcell(df):
        labels = []
        for idx, row in df.iterrows():
            label_str = str(row['label']).replace("'", "")
            label_array = [int(x) for x in label_str]
            assert len(label_array) == 9
            labels.append(label_array)
        df['label'] = labels
        return df

    if task == 'Subcell':
        # convert label into an array
        train_ds = process_labels_subcell(train_ds)
        val_ds = process_labels_subcell(val_ds)
        test_ds = process_labels_subcell(test_ds)

    # Protein sequences are one third the nucleotide length.
    max_sequence_length = cfg.task.max_len // 3 if cfg.fm.modality == "protein" else cfg.task.max_len
    train_ds = train_ds[train_ds['seq'].str.len() <= max_sequence_length]
    val_ds = val_ds[val_ds['seq'].str.len() <= max_sequence_length]
    test_ds = test_ds[test_ds['seq'].str.len() <= max_sequence_length]

    train_ds_class = DatasetFromPandas(train_ds, y_col, task)
    test_ds_class = DatasetFromPandas(test_ds, y_col, task)
    val_ds_class = DatasetFromPandas(val_ds, y_col, task)

    collate_fn = create_collate_fn(task)
    train_loader = torch.utils.data.DataLoader(train_ds_class, batch_size=model_bs, shuffle=True, collate_fn=collate_fn, num_workers=model_num_workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_ds_class, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=model_num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_ds_class, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=model_num_workers, pin_memory=True)

    print("Train set size: ", len(train_loader))
    print("Validation set size: ", len(val_loader))
    print("Test set size: ", len(test_loader))

    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        fm = fm,
        task = task,
        task_type = cfg.task.task_name,
        task_labels = cfg.task.num_classes,
        save_loc = lightning_dir,
        train_loader = train_loader,
        test_loader = test_loader,
        val_loader = val_loader,
        output_file = output_file,
        finetuned = finetuned,
        ckpt_path = ckpt_path,
        model_bs = model_bs,
        accelerator = model_accelerator,
        devices = model_devices,
    )

    unshuffled_train_loader = torch.utils.data.DataLoader(train_ds_class, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=model_num_workers, pin_memory=True)
    unshuffled_val_loader = torch.utils.data.DataLoader(val_ds_class, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=model_num_workers, pin_memory=True)
    unshuffled_test_loader = torch.utils.data.DataLoader(test_ds_class, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=model_num_workers, pin_memory=True)

    # save predictions to file
    loaders = {'train': unshuffled_train_loader, 'validation': unshuffled_val_loader, 'test': unshuffled_test_loader}
    split_frames = {'train': train_ds, 'validation': val_ds, 'test': test_ds}
    for ds_set in loaders.keys():
        logits, embeddings = predictFM(model, loaders[ds_set])
        write_prediction_artifact(
            preds_dir=preds_dir,
            split=ds_set,
            split_df=split_frames[ds_set],
            fm=fm,
            task=task,
            task_name=cfg.task.task_name,
            label_name=y_col,
            seed=seed,
            finetuned=finetuned,
            logits=logits,
            embeddings=embeddings,
        )

if __name__ == "__main__":
    main()
