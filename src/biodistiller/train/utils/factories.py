import hydra
from hydra.utils import get_class
from omegaconf import DictConfig


def _target(cfg) -> str:
    if isinstance(cfg, DictConfig):
        if "_target_" in cfg:
            return cfg._target_
    elif hasattr(cfg, "_target_"):
        return cfg._target_
    raise ValueError("Expected a Hydra config with a `_target_` entry.")


def configured_class(cfg):
    return get_class(_target(cfg))


def create_model(cfg):
    return hydra.utils.instantiate(cfg)


def create_kdist(cfg):
    return hydra.utils.instantiate(cfg)
