from typing import Any

import lightning as L
import torch
import torch.nn as nn
import torchmetrics
from torch import optim

from biodistiller.train.utils.factories import configured_class, create_kdist, create_model


class BaselineModule(L.LightningModule):
    def __init__(
        self, 
        cfg: Any,
        model_config: Any,
        datamodule: L.LightningDataModule,
        kd_config: Any = None
    ):
        super().__init__()

        self.cfg = cfg

        # Task components
        self.task_loss = self._loss_getter()

        self.model = create_model(model_config)

        # Knowledge Distillation components
        self.kd_config = kd_config
        if self.kd_config and self.kd_config.fm_names:
            self.kd_losses = nn.ModuleList([])
            for fm_name in self.kd_config.fm_names:
                for _, item_kd_config in self.kd_config.losses.items():
                    item_kd_config = item_kd_config.copy()
                    item_kd_config.fm_name = fm_name
                    item_kd_loss_cls = configured_class(item_kd_config)
                    if item_kd_loss_cls.kd_type == "repr":
                        item_kd_config.student_dim = self.model.hidden_features_size
                        item_kd_config.teacher_dim = datamodule.teacher_dim[fm_name]

                    self.kd_losses.append(create_kdist(item_kd_config))

        # Initialize metrics
        self.train_metrics = torchmetrics.MetricCollection(
            self._metric_collection_getter(task_name=self.cfg.task_name, num_classes=self.cfg.num_classes),
            prefix="train_",
        )
        self.val_metrics = self.train_metrics.clone(prefix="val_")
        self.test_metrics = self.train_metrics.clone(prefix="test_")

    def forward(self, x):
        y_logits, student_embedding = self.model(x)

        return y_logits, student_embedding

    def training_step(self, batch, batch_idx):
        x, y = batch['seq'], batch['label']
        y_logits, student_embedding = self(x)

        loss_dict = self._compute_loss(batch, y_logits, student_embedding, stage='train')
        
        if self.cfg.task_name == "multilabel":
            y_logits = torch.sigmoid(y_logits)

        # Metric logging
        batch_values = self.train_metrics(y_logits, y)
        batch_values.update(loss_dict)
        self.log_dict(batch_values, on_step=True, on_epoch=False, sync_dist=True)

        return loss_dict['train_loss']
    
    def validation_step(self, batch, batch_idx):
        x, y = batch['seq'], batch['label']
        y_logits, student_embedding = self(x)
        
        loss_dict = self._compute_loss(batch, y_logits, student_embedding, stage='val')

        if self.cfg.task_name == "multilabel":
            y_logits = torch.sigmoid(y_logits)

        batch_values = self.val_metrics(y_logits, y)
        batch_values.update(loss_dict)
        self.log_dict(batch_values, on_step=False, on_epoch=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        x, y = batch['seq'], batch['label']
        y_logits, student_embedding = self(x)

        loss_dict = self._compute_loss(batch, y_logits, student_embedding, stage='test')
        
        if self.cfg.task_name == "multilabel":
            y_logits = torch.sigmoid(y_logits)

        batch_values = self.test_metrics(y_logits, y)
        batch_values.update(loss_dict)

        if self.cfg.task_name == "multiclass":
            y_logits = y_logits.argmax(1)
        elif self.cfg.task_name == "multilabel":
            y_logits = (y_logits > 0.5).int()

        # Return y label to log them with CollectTestPredictions
        return dict(
            loss=loss_dict['test_loss'],
            y_true=y,
            y_pred=y_logits
        )

    def on_train_epoch_end(self):
        self.train_metrics.reset()
    
    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute(), sync_dist=True)
        self.val_metrics.reset()

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute(), sync_dist=True)
        self.test_metrics.reset()
    
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        # Cosine horizon in epochs: `lr_t_max` when trainer.py sets it, otherwise 100.
        t_max = (self.cfg.get("lr_t_max", None) if hasattr(self.cfg, "get") else None) or 100
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(t_max),
            eta_min=1e-6,
        )
    
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}
        
    def _compute_loss(self, batch, y_logits, student_embedding, stage: str) -> dict[str, float]:
        loss_dict = {}

        y = batch['label']

        if self.cfg.task_name in ["multilabel"]:
            y = y.float()

        if self.kd_config and self.kd_config.fm_names:

            task_loss = self.task_loss(y_logits, y)
            
            # Loop over multiple KD losses
            kd_loss = 0.0
            for _kd_loss in self.kd_losses:
                
                if _kd_loss.kd_type == "repr":
                    kd_loss += _kd_loss(student_embedding, batch[f'{_kd_loss.fm_name}_repr'])
                elif _kd_loss.kd_type == "logits":
                    kd_loss += _kd_loss(y_logits, batch[f'{_kd_loss.fm_name}_logits'])
                else:
                    raise ValueError(f'Distillation type {_kd_loss.kd_type} not supported.')
            
            if self.kd_config.loss_agg == "sum": 
                agg_loss = task_loss + kd_loss
            else:
                raise ValueError(f'Distillation aggregation type {self.kd_config.loss_agg} not supported.')

            loss_dict[f'{stage}_task_loss'] = task_loss
            loss_dict[f'{stage}_kd_loss'] = kd_loss
            loss_dict[f'{stage}_loss'] = agg_loss
        else:
            loss_dict[f'{stage}_loss'] = self.task_loss(y_logits, y)

        return loss_dict
    
    def _loss_getter(self):

        TASK_TO_LOSS_REGISTRY = {
            "multiclass": ["cross_entropy"],
            "binary": ["binary_cross_entropy"],
            "regression": ["mse_loss"],
            "multilabel": ["binary_cross_entropy"]
        }

        LOSS_FACTORY = {
            "cross_entropy": nn.functional.cross_entropy,
            "binary_cross_entropy": nn.functional.binary_cross_entropy_with_logits,
            "mse_loss": nn.functional.mse_loss,
        }

        if self.cfg.loss_name is not None:
            if self.cfg.loss_name not in TASK_TO_LOSS_REGISTRY[self.cfg.task_name]:
                raise ValueError(f"Loss {self.cfg.loss_name} is not supported for task {self.cfg.task_name}")
            return LOSS_FACTORY[self.cfg.loss_name]
        else:
            default_loss_name = TASK_TO_LOSS_REGISTRY[self.cfg.task_name][0]
            self.cfg.loss_name = default_loss_name
            return LOSS_FACTORY[default_loss_name]

    def _metric_collection_getter(self, task_name: str, num_classes: int = None):
        if task_name == "multiclass":
            return {
                "BAS": torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, average='weighted'),
                "WF1": torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average='weighted'),
                "MCC": torchmetrics.MatthewsCorrCoef(task="multiclass", num_classes=num_classes)
            }
        elif task_name == "binary":
            return {
                "AS": torchmetrics.Accuracy(task='binary'),
                "F1": torchmetrics.F1Score(task='binary'),
                "MCC": torchmetrics.MatthewsCorrCoef(task='binary')
            }
        elif task_name == "regression":
            return {
                "R2": torchmetrics.R2Score(),
                "MSE": torchmetrics.MeanSquaredError(),
                "PCC": torchmetrics.PearsonCorrCoef(),
            }
        elif task_name == "multilabel":
            return {
                "BAS": torchmetrics.Accuracy(task="multilabel", num_labels=num_classes, average='weighted'),
                "WF1": torchmetrics.F1Score(task="multilabel", num_labels=num_classes, average='weighted'),
                "MCC": torchmetrics.MatthewsCorrCoef(task="multilabel", num_labels=num_classes)
            }
        else:
            raise ValueError("Task Unsupported")
