import os
import numpy as np
import torch
import lightning as L
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from .tokenizer import NucleotideTokenizer
from torch.nn.utils.rnn import pad_sequence
from biodistiller.data.artifact_schema import ArtifactSchemaError, artifact_filename
from functools import partial
from typing import Any

def pad_both_sides(input_ids, total_size, padding_value):
    """
    Pad sequences on both sides to match a given total size.
    
    Args:
        input_ids: List of tensors to pad
        total_size: Target size for each sequence
        padding_value: Value to use for padding
    
    Returns:
        Padded tensor with shape (batch_size, total_size)
    """
    padded_sequences = []
    
    for seq in input_ids:
        seq_len = len(seq)
        
        if seq_len > total_size:
            raise ValueError(f"Sequence length {seq_len} exceeds total size {total_size}.")
        else:
            # Calculate padding needed
            total_padding = total_size - seq_len
            
            # Distribute padding between left and right
            left_padding = total_padding // 2
            right_padding = total_padding - left_padding
            
            # Create padding tensors
            left_pad = torch.full((left_padding,), padding_value, dtype=seq.dtype, device=seq.device)
            right_pad = torch.full((right_padding,), padding_value, dtype=seq.dtype, device=seq.device)
            
            # Concatenate: left_pad + sequence + right_pad
            padded_seq = torch.cat([left_pad, seq, right_pad])
        
        padded_sequences.append(padded_seq)
    
    # Stack all sequences into a single tensor
    return torch.stack(padded_sequences)

class HFDataset(Dataset):
    def __init__(
        self, 
        hfds,
        add_item_values: dict = None,
        sequence_key: str = 'seq',
        label_key: str = 'label'
    ):
        self.hfds = hfds
        self.sequence_key = sequence_key
        self.label_key = label_key
        self.add_item_values = add_item_values or {}

    def __len__(self):
        return len(self.hfds)

    def __getitem__(self, idx):
        sample = self.hfds[idx]
        item_dict = dict(
            seq=sample[self.sequence_key], 
            label=sample[self.label_key],
        )
        additional_items = {
            k: v[idx] for k, v in self.add_item_values.items()
        }
        item_dict.update(additional_items)
        return item_dict

def get_dataset_splits(cfg):
    manifest = os.environ.get("BIOD_SPLIT_MANIFEST")
    if manifest:
        from .splits import verify_splits
        verify_splits(cfg.paths.data_root, manifest, cfg.dataset_name, cfg.modality)
    ds_path = os.path.join(cfg.paths.data_root, cfg.dataset_name, cfg.modality)
    cache_dir = os.environ.get("HF_DATASETS_CACHE")
    ds_splits = load_dataset(
        ds_path,
        data_files={"train": "train.csv", "test": "test.csv", "validation": "val.csv"},
        cache_dir=cache_dir,
    )
    if "seq" in ds_splits["train"].column_names:
        sequence_column = "seq"
    elif "sequence" in ds_splits["train"].column_names:
        sequence_column = "sequence"
    else:
        raise ValueError("Dataset split must contain a 'seq' or 'sequence' column.")
    rename_columns = {}
    if sequence_column != "seq":
        rename_columns[sequence_column] = "seq"
    if cfg.label_name != "label":
        rename_columns[cfg.label_name] = "label"

    ds_splits = ds_splits.select_columns([sequence_column, cfg.label_name])
    if rename_columns:
        ds_splits = ds_splits.rename_columns(rename_columns)

    if cfg.dataset_sname == "Subcell":
        ds_splits = ds_splits.map(
            lambda b: {"label": [[int(c) for c in s if c in "01"] for s in b["label"]]},
            batched=True
        )

    ds_splits = ds_splits.filter(lambda example: len(example['seq']) <= cfg.max_len) 
    return ds_splits

def load_teacher_artifact_array(path, schema_key):
    with np.load(path, allow_pickle=False) as data:
        if not {"embeddings", "logits"}.issubset(data.files):
            raise ArtifactSchemaError(f"{path}: expected embeddings and logits")
        array = data[schema_key]
    array = np.asarray(array)
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return array


def teacher_artifact_path(prediction_root, task_name: str, artifact_id: str, split: str) -> str:
    """Return the standardized teacher/ensemble artifact path for a KD artifact id."""
    try:
        model_name, seed, finetuned = artifact_id.rsplit("_", 2)
    except ValueError as exc:
        raise ValueError(
            f"KD artifact id must be encoded as {{model}}_{{seed}}_{{finetuned}}, got {artifact_id!r}"
        ) from exc
    path = os.path.join(
        prediction_root,
        task_name,
        artifact_filename(model_name, split, int(seed), int(finetuned)),
    )
    return path


class GenomicDataModule(L.LightningDataModule):

    def __init__(
            self, 
            cfg,
            kd_cfg: Any = None
        ):
        super().__init__()

        self.cfg = cfg
        self.kd_cfg = kd_cfg
        self.setup_done = False

    def setup(self, stage: str = None):
        if self.setup_done:
            return self

        self.teacher_dim = {}
        self.kd_columns = []
        
        ds_splits = get_dataset_splits(self.cfg)

        # Compute sequences max_length for padding
        overall_max = 0
        for split_name, ds in ds_splits.items():
            max_len_split = max(len(x) for x in ds["seq"])
            overall_max = max(overall_max, max_len_split)
        
        # Load both embeddings and logits for each teacher.
        if self.kd_cfg is not None and self.kd_cfg.fm_names:
            for split in ['train', 'test', 'validation']:
                for fm_name in self.kd_cfg.fm_names:
                    # Representations
                    latents = load_teacher_artifact_array(
                        teacher_artifact_path(
                            self.cfg.paths.fm_prediction_root,
                            self.cfg.dataset_sname,
                            fm_name,
                            split,
                        ),
                        schema_key='embeddings',
                    )
                    if latents.shape[0] != len(ds_splits[split]):
                        raise ArtifactSchemaError(
                            f"{fm_name} {split} embeddings have {latents.shape[0]} samples, "
                            f"expected {len(ds_splits[split])}"
                        )
                    repr_column = f'{fm_name}_repr'
                    repr_rows = latents.tolist()
                    ds_splits[split] = ds_splits[split].map(
                        lambda _, idx, rows=repr_rows, column=repr_column: {column: rows[idx]},
                        with_indices=True,
                    )
                    self.kd_columns.append(f'{fm_name}_repr')
                    self.teacher_dim[fm_name] = latents.shape[-1] if latents.ndim > 1 else 1

                    # Logits
                    logits = load_teacher_artifact_array(
                        teacher_artifact_path(
                            self.cfg.paths.fm_prediction_root,
                            self.cfg.dataset_sname,
                            fm_name,
                            split,
                        ),
                        schema_key='logits',
                    )
                    self.kd_columns.append(f'{fm_name}_logits')
                    if logits.shape[0] != len(ds_splits[split]):
                        raise ArtifactSchemaError(
                            f"{fm_name} {split} logits have {logits.shape[0]} samples, "
                            f"expected {len(ds_splits[split])}"
                        )
                    logits_column = f'{fm_name}_logits'
                    logits_rows = logits.tolist()
                    ds_splits[split] = ds_splits[split].map(
                        lambda _, idx, rows=logits_rows, column=logits_column: {column: rows[idx]},
                        with_indices=True,
                    )

        if 'validation' not in ds_splits.keys():
            split_cfg = self.cfg.train_val_split
            if isinstance(split_cfg, (list, tuple)) and len(split_cfg) == 2:
                train_w, val_w = split_cfg
                val_size = float(val_w) / float(train_w + val_w)
            elif isinstance(split_cfg, (int, float)):
                val_size = float(split_cfg)
                if val_size > 1.0:
                    raise ValueError("train_val_split as scalar must be in (0, 1].")
            else:
                raise ValueError("train_val_split must be a float or a 2-item list/tuple.")

            split = ds_splits['train'].train_test_split(test_size=val_size, seed=self.cfg.seed)
            ds_splits['train'] = split['train']
            ds_splits['validation'] = split['test']

        if self.cfg.tokens == "nucleotides":
            self.tokenizer = NucleotideTokenizer()
        else:
            raise ValueError(f"Tokens type {self.cfg.tokens} not recognized.")
        
        # Tokenize
        ds_splits = ds_splits.map(lambda x: {"input_ids": x["seq"]})

        if self.cfg.task_name in ["multiclass", "binary"]:

            # Define sampler if needed
            if self.cfg.use_weighted_sampler:
                targets = ds_splits['train']['label']
                unique_labels, class_counts = np.unique(targets, return_counts=True)
                class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)

                # Map class weights to sample weights
                sample_weights = class_weights[targets]

                generator = torch.Generator().manual_seed(self.cfg.seed)
                self.sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                    generator=generator
                )

        collate_columns = ['input_ids', 'label']
        if self.kd_columns:
            collate_columns += self.kd_columns

        def collate_fn(batch, columns=collate_columns, min_length=self.cfg.min_length, train_split=True):
            
            out_dict = {k: torch.tensor([d[k] for d in batch]) for k in columns if k != "input_ids"}

            import random

            _RC_MAP = str.maketrans("ACGT", "TGCA")

            def reverse_complement(seq: str, p: float=0.5) -> str:
                if random.random() < p:
                    return seq.translate(_RC_MAP)[::-1]
                else:
                    return seq

            if self.cfg.rcomplement and train_split:
                input_ids = [reverse_complement(item["input_ids"]) for item in batch]
            else:
                input_ids = [item["input_ids"] for item in batch]

            # Pad input ids
            input_ids = [torch.tensor(self.tokenizer(seq)) for seq in input_ids]

            if isinstance(min_length, int):
                padded_input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer._convert_token_to_id(self.tokenizer.pad_token))

                current_length = padded_input_ids.size(1)

                if current_length < min_length:
                    # Number of padding elements to add
                    pad_size = min_length - current_length

                    pad_shape = list(padded_input_ids.shape)
                    pad_shape[1] = pad_size
                    pad_tensor = torch.full(pad_shape, fill_value=self.tokenizer._convert_token_to_id(self.tokenizer.pad_token), dtype=padded_input_ids.dtype, device=padded_input_ids.device)

                    # Concatenate along the sequence length dimension (dim=1)
                    padded_input_ids = torch.cat([padded_input_ids, pad_tensor], dim=1)
            elif min_length == "sym_max":
                padded_input_ids = pad_both_sides(input_ids, total_size=overall_max, padding_value=self.tokenizer._convert_token_to_id(self.tokenizer.pad_token))
            else:
                raise ValueError(f"min_length {self.cfg.min_length} not recognized.")

            out_dict['seq'] = padded_input_ids

            return out_dict

        self.collate_fn = collate_fn

        self.ds_splits = ds_splits
        
        # No need to repeat setup
        self.setup_done = True

        return self

    def train_dataloader(self):
        dataloader_kwargs = {}
        if self.cfg.use_weighted_sampler: 
            dataloader_kwargs['sampler'] = self.sampler

        dataloader_kwargs['shuffle'] = not self.cfg.use_weighted_sampler
        return DataLoader(self.ds_splits['train'], batch_size=self.cfg.batch_size, collate_fn=partial(self.collate_fn, train_split=True), **dataloader_kwargs)

    def val_dataloader(self):
        return DataLoader(self.ds_splits['validation'], batch_size=128, shuffle=False, collate_fn=partial(self.collate_fn, train_split=False))

    def test_dataloader(self):
        return DataLoader(self.ds_splits['test'], batch_size=128, shuffle=False, collate_fn=partial(self.collate_fn, train_split=False))
