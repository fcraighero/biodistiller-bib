import json
import os
import sys
import tempfile

from torch.utils.data import Dataset
import torch
from tqdm import tqdm
import lightning as L
from torchmetrics import Accuracy, F1Score, MatthewsCorrCoef, R2Score, MeanSquaredError, PearsonCorrCoef
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
import warnings
from collections import namedtuple
from functools import partial
from multimolecule import RnaTokenizer, RnaFmForSequencePrediction, RnaMsmForSequencePrediction, UtrLmForSequencePrediction
import numpy as np
import copy
from types import SimpleNamespace
warnings.filterwarnings("ignore")


def _resolve_task_setting(setting, task):
    if isinstance(setting, dict):
        return setting[task]
    return setting


def load_multimolecule_tokenizer(model_name):
    """Load a multimolecule tokenizer with a config fallback for newer transformers."""
    try:
        return RnaTokenizer.from_pretrained(model_name)
    except AttributeError as exc:
        if "special_tokens" not in str(exc) and "keys" not in str(exc):
            raise

        from huggingface_hub import snapshot_download

        print(
            f"Warning: RnaTokenizer failed for {model_name} ({exc}). "
            "Trying patched local tokenizer config fallback."
        )
        local_dir = snapshot_download(
            repo_id=model_name,
            local_dir=os.path.join(
                tempfile.gettempdir(),
                "multimolecule_tokenizer_fallback",
                model_name.replace("/", "_"),
            ),
            local_dir_use_symlinks=False,
        )
        tok_cfg = os.path.join(local_dir, "tokenizer_config.json")
        if os.path.exists(tok_cfg):
            with open(tok_cfg, encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg.get("extra_special_tokens"), list):
                cfg["extra_special_tokens"] = {}
                with open(tok_cfg, "w", encoding="utf-8") as f:
                    json.dump(cfg, f, indent=2)
        return RnaTokenizer.from_pretrained(local_dir, trust_remote_code=True)


class DatasetFromPandas(Dataset):
    def __init__(self, df, y_col, task):
        self.df = df
        self.counts = list(self.df[y_col])
        self.sequences = list(self.df['seq'])
        self.task = task

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        X = str(self.sequences[idx])
        
        if self.task == 'Subcell':
            y = self.counts[idx]
            y = torch.from_numpy(np.array(y))
        elif self.task in ['ncRNA', 'OCR', 'Enhancers']:
            y = torch.tensor(int(self.counts[idx]), dtype=torch.long)
        else:
            y = float(self.counts[idx])
            y = np.array([y])
            y = torch.from_numpy(y)

        return X, y

class FM(L.LightningModule):
    def __init__(self, lr, num_epochs, fm, task, task_type, task_labels, output_file):
        super().__init__()

        self.device_attr = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fm = fm
        self.task = task
        self.task_type = _resolve_task_setting(task_type, task)
        self.task_labels = _resolve_task_setting(task_labels, task)
        self.output_file = output_file

        if self.fm == 'rnafm':
            self.tokenizer = load_multimolecule_tokenizer("multimolecule/rnafm")
            self.model = RnaFmForSequencePrediction.from_pretrained("multimolecule/rnafm", problem_type=self.task_type, num_labels=self.task_labels)
        elif self.fm == 'rnamsm':
            self.tokenizer = load_multimolecule_tokenizer("multimolecule/rnamsm")
            self.model = RnaMsmForSequencePrediction.from_pretrained("multimolecule/rnamsm", problem_type=self.task_type, num_labels=self.task_labels)
        elif self.fm == 'utrlmteel':
            self.tokenizer = load_multimolecule_tokenizer("multimolecule/utrlm-te_el")
            self.model = UtrLmForSequencePrediction.from_pretrained("multimolecule/utrlm-te_el", problem_type=self.task_type, num_labels=self.task_labels)
        elif self.fm == 'utrlmmrl':
            self.tokenizer = load_multimolecule_tokenizer("multimolecule/utrlm-mrl")
            self.model = UtrLmForSequencePrediction.from_pretrained("multimolecule/utrlm-mrl", problem_type=self.task_type, num_labels=self.task_labels)
        elif self.fm == 'hyenadna1m':
            checkpoint = 'LongSafari/hyenadna-large-1m-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, num_labels=self.task_labels)
            self.max_length = 1024
        elif self.fm == 'ntv3':
            from huggingface_hub import snapshot_download

            workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            ntv3_base_path = os.path.join(workspace_root, "ntv3_base_model")
            if not os.path.exists(ntv3_base_path):
                ntv3_base_path = snapshot_download("InstaDeepAI/ntv3_base_model", local_dir=ntv3_base_path)
            if ntv3_base_path not in sys.path:
                sys.path.insert(0, ntv3_base_path)

            self.tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/NTv3_650M_post", trust_remote_code=True)
            self.model = AutoModel.from_pretrained("InstaDeepAI/NTv3_650M_post", trust_remote_code=True)
            self.final_linear = torch.nn.Linear(1536, self.task_labels)
            self.max_length = 1024
        elif self.fm == 'esm2':
            self.tokenizer = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D', trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained('facebook/esm2_t33_650M_UR50D', device_map="auto", trust_remote_code=True, num_labels=self.task_labels)
            self.max_length = self.tokenizer.model_max_length
        is_accelerate_dispatched = hasattr(self.model, "hf_device_map") and self.model.hf_device_map is not None
        if not is_accelerate_dispatched:
            self.model.to(self.device_attr)
        else:
            print("Model is accelerate-dispatched; skipping manual .to(device).")
        if hasattr(self, "final_linear"):
            self.final_linear.to(self.device_attr)
        self.model.train()
        
        self.lr = lr
        self.num_epochs = num_epochs
        
        self.validation_y_true = []
        self.validation_y_pred = []
        self.test_y_true = []
        self.test_y_pred = []
        self.relu_act = torch.nn.ReLU()

        # metrics 
        if self.task in ['ncRNA', 'OCR', 'Enhancers']:
            self.accuracy_metric = Accuracy(task='multiclass', num_classes=self.task_labels, average='weighted').to(self.device_attr)
            self.f1_metric = F1Score(task='multiclass', num_classes=self.task_labels, average='weighted').to(self.device_attr)
            self.mcc_metric = MatthewsCorrCoef(num_classes=self.task_labels, task='multiclass').to(self.device_attr)
            self.loss_fn = torch.nn.CrossEntropyLoss()
        elif self.task == 'Subcell':
            self.accuracy_metric = Accuracy(task='multilabel', num_labels=self.task_labels, average='weighted').to(self.device_attr)
            self.f1_metric = F1Score(task='multilabel', num_labels=self.task_labels, average='weighted').to(self.device_attr)
            self.mcc_metric = MatthewsCorrCoef(num_labels=self.task_labels, task='multilabel').to(self.device_attr)
            self.loss_fn = torch.nn.BCEWithLogitsLoss()
        else:
            self.r2_metric = R2Score().to(self.device_attr)
            self.mse_metric = MeanSquaredError().to(self.device_attr)
            self.pcc_metric = PearsonCorrCoef().to(self.device_attr)
            self.loss_fn = torch.nn.MSELoss()

    def forward(self, input, label=None, attention_mask=None, species_ids=None):
        if self.fm == 'hyenadna1m':
            output = self.model(input)
        elif self.fm == 'ntv3':
            if species_ids is None:
                species_ids = torch.full(
                    (input.shape[0],),
                    27,
                    dtype=torch.long,
                    device=self.device_attr,
                )
            torch_outs = self.model(
                input_ids=input,
                species_ids=species_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            # Compute sequences embeddings
            embeddings = torch_outs['hidden_states'][-1]
            # Add embed dimension axis
            attention_mask = torch.unsqueeze(attention_mask, dim=-1)
            # Compute mean embeddings per sequence
            fts = torch.sum(attention_mask*embeddings, axis=-2)/torch.sum(attention_mask, axis=1)

            output = SimpleNamespace(logits=self.final_linear(fts))
        elif self.fm == 'esm2':
            output = self.model(**input)
        else:
            output = self.model(**input, labels=label)

        return output

    def _probabilities_from_logits(self, logits):
        if self.task_type == 'multiclass':
            return torch.softmax(logits, dim=-1)
        if self.task_type == 'multilabel':
            return torch.sigmoid(logits)
        return logits

    def _get_loss(self, batch):
        # get features and labels
        x, y = batch
        y = y.to(self.device_attr).float()

        if self.fm == 'hyenadna1m':
            tok_out = self.tokenizer(
                x,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
            )
            tok_seq = tok_out["input_ids"].to(self.device_attr).long()
            attention_mask = tok_out.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device_attr).bool()
            else:
                pad_id = self.tokenizer.pad_token_id
                attention_mask = tok_seq != pad_id if pad_id is not None else torch.ones_like(tok_seq, dtype=torch.bool)
            output = self.forward(input=tok_seq, attention_mask=attention_mask)
            raw_logits = output.logits.squeeze(1).float()
            probabilities = self._probabilities_from_logits(raw_logits)
            if self.task_type in ['regression', 'multilabel']:
                loss = self.loss_fn(raw_logits, y.to(self.device_attr).float())
            else:
                loss = self.loss_fn(raw_logits, y.long().view(-1))

            return loss, probabilities, raw_logits, y
        elif self.fm == 'ntv3':
            inputs = self.tokenizer(
                x,
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
            )["input_ids"].to(self.device_attr)
            attention_mask = inputs != self.tokenizer.pad_token_id
            output = self.forward(input=inputs, attention_mask=attention_mask)
            raw_logits = output.logits.squeeze(1).float()
            probabilities = self._probabilities_from_logits(raw_logits)
            if self.task_type in ['regression', 'multilabel']:
                loss = self.loss_fn(raw_logits, y.to(self.device_attr).float())
            else:
                loss = self.loss_fn(raw_logits, y.long().view(-1))

            return loss, probabilities, raw_logits, y
        elif self.fm == 'esm2':
            tok_seq = self.tokenizer(x, padding=True, truncation=False, return_tensors="pt").to(self.device_attr)
            output = self.forward(tok_seq)
            raw_logits = output.logits.float().squeeze(1)
            probabilities = self._probabilities_from_logits(raw_logits)
            if self.task_type in ['regression', 'multilabel']:
                loss = self.loss_fn(raw_logits, y.to(self.device_attr).float())
            else:
                loss = self.loss_fn(raw_logits, y.long().view(-1))

            return loss, probabilities, raw_logits, y
        else:
            inputs = self.tokenizer(x, return_tensors="pt", padding=True)
            # Ensure all tensors in inputs are on the correct device
            inputs = {k: v.to(self.device_attr) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            output = self.forward(input=inputs, label=y)
            raw_logits = output.logits.float()
            probabilities = self._probabilities_from_logits(raw_logits)

            return output.loss, probabilities, raw_logits, y

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        # cosine annealing scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.num_epochs, eta_min=1e-6)
        
        return [optimizer], [scheduler]
    
    def on_load_checkpoint(self, checkpoint):
        """Drop cached rotary buffers that may not match after dependency changes."""
        if "state_dict" not in checkpoint:
            return
        state_dict = checkpoint["state_dict"]
        keys_to_remove = [
            key for key in state_dict if "cos_cached" in key or "sin_cached" in key
        ]
        for key in keys_to_remove:
            del state_dict[key]
        if keys_to_remove:
            print(
                f"Filtered out {len(keys_to_remove)} cached buffer keys "
                "from checkpoint (cos_cached/sin_cached)"
            )

    def training_step(self, batch):
        loss, _, _, _ = self._get_loss(batch)
        self.log('train/loss', loss, batch_size=1)

        return loss
    
    def validation_step(self, batch):
        loss, y_pred_val, _, y_true_val = self._get_loss(batch)
        if self.task_type == 'regression':
            if y_pred_val.dim() == 2:
                y_pred_val = y_pred_val.squeeze(1)
            for x in y_pred_val:
                self.validation_y_pred.append(x.item())
            for x in y_true_val:
                self.validation_y_true.append(x.item())
        else:
            for x in y_pred_val:
                self.validation_y_pred.append(x.cpu().numpy())
            for x in y_true_val:
                self.validation_y_true.append(x.cpu().numpy())

        self.log('val/loss', loss, batch_size=1)

        return loss
    
    def on_validation_epoch_end(self):
        if self.task_type == 'regression':
            self.validation_y_pred = np.array(self.validation_y_pred)
            self.validation_y_true = np.array(self.validation_y_true)
            r2_perf = self.r2_metric(preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr), target = torch.from_numpy(self.validation_y_true).to(self.device_attr))
            pcc_2 = self.pcc_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            mse_val = self.mse_metric(preds = torch.from_numpy(self.validation_y_true).to(self.device_attr), target = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            self.validation_y_true = []
            self.validation_y_pred = []

            self.output_file.write("Validation R2: " + str(r2_perf) + "\n")
            self.output_file.flush()
            self.output_file.write("Validation PCC: " + str(pcc_2) + "\n")
            self.output_file.flush()
            self.output_file.write("Validation MSE: " + str(mse_val) + "\n")
            self.output_file.flush()

            self.log('val/r2', r2_perf, batch_size=1)
            self.log('val/pcc', pcc_2, batch_size=1)
            self.log('val/mse', mse_val, batch_size=1)
            print("Validation R2: ", r2_perf)
            print("Validation PCC: ", pcc_2)
            print("Validation MSE: ", mse_val)

            return r2_perf
        else:
            self.validation_y_true = np.array(self.validation_y_true)
            self.validation_y_pred = np.array(self.validation_y_pred)
            self.validation_y_pred = np.reshape(self.validation_y_pred, (len(self.validation_y_true), self.task_labels))

            if self.task in ['ncRNA', 'OCR', 'Enhancers']:
                self.validation_y_pred = np.argmax(np.array(self.validation_y_pred), axis=1)
            elif self.task in ['Subcell']:
                self.validation_y_pred = (self.validation_y_pred >= 0.5).astype(int)

            f1_perf = self.f1_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            self.output_file.write("Validation WF1: " + str(f1_perf) + "\n")
            self.output_file.flush()
            validation_acc = self.accuracy_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            self.output_file.write("Validation BAS: " + str(validation_acc) + "\n")
            self.output_file.flush()
            mcc_validation = self.mcc_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr).int(), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            self.output_file.write("Validation MCC: " + str(mcc_validation))
            self.output_file.flush()

            self.log('val/f1', f1_perf, batch_size=1)
            self.log('val/acc', validation_acc)
            self.log('val/mcc', mcc_validation)
            print("Validation BAS: ", validation_acc)
            print("Validation WF1: ", f1_perf)
            print("Validation MCC: ", mcc_validation)

            # reset the lists for the next epoch
            self.validation_y_true = []
            self.validation_y_pred = []

            return f1_perf
    
    def test_step(self, batch):
        loss, y_pred_test, _, y_true_test = self._get_loss(batch)
        if self.task_type == 'regression':
            if y_pred_test.dim() == 2:
                y_pred_test = y_pred_test.squeeze(1)
            for x in y_pred_test:
                self.test_y_pred.append(x.item())
            for x in y_true_test:
                self.test_y_true.append(x.item())
        else:
            for x in y_pred_test:
                self.test_y_pred.append(x.cpu().numpy())
            for x in y_true_test:
                self.test_y_true.append(x.cpu().numpy())

        self.log('test/loss', loss, batch_size=1)

        return loss
    
    def on_test_epoch_end(self):
        if self.task_type == 'regression':
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_true = np.array(self.test_y_true)
            r2_perf = self.r2_metric(preds = torch.from_numpy(self.test_y_pred).to(self.device_attr), target = torch.from_numpy(self.test_y_true).to(self.device_attr))
            pcc_2 = self.pcc_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            mse_test = self.mse_metric(preds = torch.from_numpy(self.test_y_pred).to(self.device_attr), target = torch.from_numpy(self.test_y_true).to(self.device_attr))
            self.test_y_true = []
            self.test_y_pred = []

            self.output_file.write("Test R2: " + str(r2_perf) + "\n")
            self.output_file.flush()
            self.output_file.write("Test PCC: " + str(pcc_2) + "\n")
            self.output_file.flush()
            self.output_file.write("Test MSE: " + str(mse_test) + "\n")
            self.output_file.flush()

            self.log('test/r2', r2_perf, batch_size=1)
            self.log('test/pcc', pcc_2, batch_size=1)
            self.log('test/mse', mse_test, batch_size=1)
            print("Test R2: ", r2_perf)
            print("Test PCC: ", pcc_2)
            print("Test MSE: ", mse_test)

            return r2_perf
        else:
            self.test_y_true = np.array(self.test_y_true)
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_pred = np.reshape(self.test_y_pred, (len(self.test_y_true), self.task_labels))

            if self.task in ['ncRNA', 'OCR', 'Enhancers']:
                self.test_y_pred = np.argmax(np.array(self.test_y_pred), axis=1)
            elif self.task in ['Subcell']:
                self.test_y_pred = (self.test_y_pred >= 0.5).astype(int)

            f1_perf = self.f1_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            self.output_file.write("Test WF1: " + str(f1_perf) + "\n")
            self.output_file.flush()
            test_acc = self.accuracy_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            self.output_file.write("Test BAS: " + str(test_acc) + "\n")
            self.output_file.flush()
            mcc_test = self.mcc_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr).int(), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            self.output_file.write("Test MCC: " + str(mcc_test))
            self.output_file.flush()

            self.log('test/f1', f1_perf, batch_size=1)
            self.log('test/acc', test_acc)
            self.log('test/mcc', mcc_test)
            print("Test BAS: ", test_acc)
            print("Test WF1: ", f1_perf)
            print("Test MCC: ", mcc_test)

            # reset the lists for the next epoch
            self.test_y_true = []
            self.test_y_pred = []

            return f1_perf

def trainFM(
    num_epochs,
    lr,
    fm,
    task,
    task_type,
    task_labels,
    save_loc,
    train_loader,
    test_loader,
    val_loader,
    output_file,
    finetuned,
    ckpt_path,
    model_bs=128,
    logger=None,
    accelerator="auto",
    devices=1,
):
    grad_accum_steps = 1 if model_bs >= 128 else max(1, 128 // model_bs)
    trainer = L.Trainer(
        default_root_dir=save_loc,
        accelerator=accelerator,
        devices=devices,
        logger=logger,
        max_epochs=num_epochs,
        accumulate_grad_batches=grad_accum_steps,
        callbacks=[
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=save_loc,
                monitor='val/loss',
                save_top_k=2,
                save_last=True,
            ),
            L.pytorch.callbacks.LearningRateMonitor("epoch"),
            L.pytorch.callbacks.EarlyStopping(monitor="val/loss", patience=20),
        ],
    )
    if trainer.logger is not None:
        trainer.logger._log_graph = False
        trainer.logger._default_hp_metric = None

    resume_ckpt_path = None
    if finetuned == 1 and ckpt_path is None:
        last_ckpt_path = os.path.join(save_loc, "last.ckpt")
        if os.path.exists(last_ckpt_path):
            resume_ckpt_path = last_ckpt_path
            print(f"Found existing checkpoint at {last_ckpt_path}. Resuming training from checkpoint...")
        else:
            print("No existing checkpoint found. Starting training from scratch...")

    model = FM(lr, num_epochs, fm, task, task_type, task_labels, output_file)
    pytorch_total_params = sum(p.numel() for p in model.parameters())
    print("Total FM Model parameters: ", pytorch_total_params)
    if finetuned == 1 and ckpt_path is None:
        trainer.fit(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=resume_ckpt_path,
        )
        test_result = trainer.test(model, dataloaders=test_loader, verbose=False)
        result = {"test": test_result}
    elif finetuned == 1 and ckpt_path is not None:
        model = FM.load_from_checkpoint(
            ckpt_path,
            lr=lr,
            num_epochs=num_epochs,
            fm=fm,
            task=task,
            task_type=task_type,
            task_labels=task_labels,
            output_file=output_file,
        )
        test_result = trainer.test(model, dataloaders=test_loader, verbose=False)
        result = {"test": test_result}
    else:
        result = {"test": {"test/loss": 0.0, "test/r2": 0.0, "test/pcc": 0.0, "test/mse": 0.0, "test/f1": 0.0, "test/acc": 0.0, "test/mcc": 0.0}}

    return model, result

def collate_fm_batch(batch, task):
    sequences, targets = zip(*batch)
    if task != 'Subcell':
        targets = torch.tensor(targets)
    else:
        targets = torch.stack(targets)
    return sequences, targets


def create_collate_fn(task):
    return partial(collate_fm_batch, task=task)

Output = namedtuple("Output", ["logits", "loss"])

class DummySequenceHead(torch.nn.Module):
    def forward(self, x, y):
        logits = x
        loss = y
        return Output(logits, loss)

def predictFM(model, dataloader):
    model.eval()
    
    # Temporarily remove output_file to allow deepcopy (file objects can't be pickled)
    output_file_backup = None
    if hasattr(model, 'output_file'):
        output_file_backup = model.output_file
        model.output_file = None
    
    try:
        # Create a deep copy for getting features (with dummy sequence head)
        ft_model = copy.deepcopy(model)
        ft_model.eval()
        # Move to correct device (deepcopy might not preserve device placement)
        ft_model.to(model.device_attr)
        # Replace sequence_head with DummySequenceHead to get features before the head
        if hasattr(ft_model.model, 'sequence_head'):
            ft_model.model.sequence_head = DummySequenceHead().to(ft_model.device_attr)
        # Restore output_file reference (not needed for prediction, but keep it for consistency)
        if output_file_backup is not None:
            ft_model.output_file = output_file_backup

        # Create a deep copy for getting logits
        log_model = copy.deepcopy(model)
        log_model.eval()
        # Move to correct device
        log_model.to(model.device_attr)
        # Restore output_file reference
        if output_file_backup is not None:
            log_model.output_file = output_file_backup
    finally:
        # Restore output_file to original model
        if output_file_backup is not None:
            model.output_file = output_file_backup

    out_logits = []
    out_repr = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            x, y = batch

            _, _, logs, _ = log_model._get_loss(batch)
            
            if ft_model.fm in ['utrlmteel', 'utrlmmrl', 'rnafm', 'rnamsm']:
                inputs = ft_model.tokenizer(x, return_tensors="pt", padding=True)
                inputs = {k: v.to(ft_model.device_attr) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

                if hasattr(ft_model.model, 'utrlm'):
                    base_output = ft_model.model.utrlm(**inputs, output_hidden_states=True)
                    fts = base_output.last_hidden_state[:, 0, :]
                elif hasattr(ft_model.model, 'rnafm'):
                    base_output = ft_model.model.rnafm(**inputs, output_hidden_states=True)
                    fts = base_output.last_hidden_state[:, 0, :]
                elif hasattr(ft_model.model, 'rnamsm'):
                    base_output = ft_model.model.rnamsm(**inputs, output_hidden_states=True)
                    fts = base_output.last_hidden_state[:, 0, :]
                else:
                    base_output = ft_model.model(**inputs, output_hidden_states=True)
                    if hasattr(base_output, 'last_hidden_state'):
                        last_hidden = base_output.last_hidden_state
                    elif hasattr(base_output, 'hidden_states') and base_output.hidden_states is not None:
                        last_hidden = base_output.hidden_states[-1]
                    else:
                        raise ValueError(f"Could not extract hidden states from {ft_model.fm} model")
                    fts = last_hidden[:, 0, :]

                logs = logs.squeeze(1)
            elif ft_model.fm == 'hyenadna1m':
                inputs = ft_model.tokenizer(
                    x,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=ft_model.max_length,
                )
                inputs = {k: v.to(ft_model.device_attr) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                input_ids = inputs["input_ids"]
                if "attention_mask" in inputs:
                    attention_mask = inputs["attention_mask"].bool()
                else:
                    pad_id = ft_model.tokenizer.pad_token_id
                    attention_mask = input_ids != pad_id if pad_id is not None else torch.ones_like(input_ids, dtype=torch.bool)
                
                base_model = ft_model.model 
                base_output = base_model(input_ids, output_hidden_states=True)
                last_hidden = base_output.hidden_states[-1]
                
                mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                fts = sum_embeddings / sum_mask

            elif ft_model.fm == 'ntv3':
                inputs = ft_model.tokenizer(
                    x,
                    return_tensors="pt",
                    padding="max_length",
                    max_length=ft_model.max_length,
                    truncation=True,
                )
                inputs = {k: v.to(ft_model.device_attr) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                input_ids = inputs["input_ids"]
                attention_mask = input_ids != ft_model.tokenizer.pad_token_id
                species_ids = torch.full(
                    (input_ids.shape[0],),
                    27,
                    dtype=torch.long,
                    device=ft_model.device_attr,
                )
                
                # Get hidden states
                base_output = ft_model.model(
                    input_ids=input_ids,
                    species_ids=species_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                last_hidden = base_output['hidden_states'][-1]
                
                # Mean pooling with attention mask
                mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                fts = sum_embeddings / sum_mask
            else:
                # Protein and other sequence-classification models use mean pooling.
                inputs = ft_model.tokenizer(x, return_tensors="pt", padding=True)
                inputs = {k: v.to(ft_model.device_attr) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                
                # For other model types, get from model output
                base_output = ft_model.model(**inputs, output_hidden_states=True)
                if hasattr(base_output, 'last_hidden_state'):
                    last_hidden = base_output.last_hidden_state
                elif hasattr(base_output, 'hidden_states') and base_output.hidden_states is not None:
                    last_hidden = base_output.hidden_states[-1]
                else:
                    raise ValueError(f"Could not extract hidden states from {ft_model.fm} model")

                # Mean pooling: average over sequence length dimension (dim=1)
                attention_mask = inputs.get('attention_mask', None)
                if attention_mask is not None:
                    # Mask out padding tokens before averaging
                    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                    sum_embeddings = torch.sum(last_hidden * mask_expanded, dim=1)
                    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                    fts = sum_embeddings / sum_mask
                else:
                    fts = torch.mean(last_hidden, dim=1)

            logs_np = logs.detach().cpu().numpy()
            fts_np = fts.detach().cpu().numpy()
            
            for log in logs_np:
                out_logits.append(log)
            for ft in fts_np:
                out_repr.append(ft)

    return out_logits, out_repr
