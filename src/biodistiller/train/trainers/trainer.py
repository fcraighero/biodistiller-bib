from biodistiller.data import GenomicDataModule
from biodistiller.train.modules.modules import BaselineModule
from biodistiller.train.modules.callbacks import CollectTestPredictions
from biodistiller.train.utils.metrics import get_metric_mode

from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
import lightning as L

from omegaconf import OmegaConf, open_dict
import os


def train_module(cfg):
    """Train a module using the given configuration.

    Args:
        cfg: Configuration object.

    Returns:
        None
    """

    L.seed_everything(cfg.seed)

    datamodule = GenomicDataModule(cfg.task, kd_cfg=cfg.get('kd', None)).setup()

    # With both settings null, Lightning's default max_epochs (1000) applies and modules.py
    # uses T_max=100. When only max_epochs is set, the cosine horizon follows it so that a
    # short run still anneals.
    trainer_cfg = cfg.get("trainer", None) or {}
    max_epochs = trainer_cfg.get("max_epochs", None)
    lr_t_max = trainer_cfg.get("lr_t_max", None) or max_epochs
    if lr_t_max is not None:
        with open_dict(cfg.module):
            cfg.module.lr_t_max = int(lr_t_max)

    module = BaselineModule(cfg=cfg.module, model_config=cfg.model, kd_config=cfg.get('kd', None), datamodule=datamodule)
    
    metric, mode = get_metric_mode(cfg.task.task_name)

    # Callbacks
    callbacks = [
        LearningRateMonitor(logging_interval='epoch'), 
        EarlyStopping(monitor=metric, mode=mode, patience=20),
        ModelCheckpoint(monitor=metric, mode=mode, save_top_k=1, dirpath=os.getcwd(),
                        filename="best", enable_version_counter=False, save_last=True)]

    # Trainer keyword args
    add_ons_dict = dict(
        callbacks=callbacks,
    )
    if max_epochs is not None:
        add_ons_dict['max_epochs'] = int(max_epochs)
    add_ons_dict['callbacks'].append(CollectTestPredictions('test_predictions.csv'))

    OmegaConf.save(cfg, os.path.join(os.getcwd(), "config.yaml"))

    if trainer_cfg.get("csv_logger", False):
        from lightning.pytorch.loggers import CSVLogger
        add_ons_dict["logger"] = CSVLogger(os.getcwd(), version=0)

    trainer = L.Trainer(
        devices="auto",
        accelerator=trainer_cfg.get("accelerator", "auto"),
        enable_progress_bar=False,
        **add_ons_dict
    )

    if os.path.exists(os.path.join(os.getcwd(), 'last.ckpt')):
        print("Loading last checkpoint...")
        trainer.fit(module, datamodule=datamodule, ckpt_path=os.path.join(os.getcwd(), 'last.ckpt'))
    else:
        trainer.fit(module, datamodule=datamodule)

    if trainer.interrupted:
        print("Training was interrupted. Skipping testing.")
        return

    trainer.test(module, datamodule=datamodule, ckpt_path='best')
