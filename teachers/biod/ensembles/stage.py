from __future__ import annotations

import hydra
from omegaconf import OmegaConf

from biod.ensembles.fusion import run_ensemble_stage


@hydra.main(config_path="../../config", config_name="ensemble", version_base="1.1")
def main(cfg) -> None:
    """Hydra entrypoint for paper ensemble artifact generation."""
    OmegaConf.resolve(cfg)
    run_ensemble_stage(cfg)


if __name__ == "__main__":
    main()
