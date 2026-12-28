import hydra
from dotenv import load_dotenv
from omegaconf import OmegaConf

import biodistiller.kd.kd_losses  # noqa: F401
import biodistiller.models  # noqa: F401
from biodistiller.train.trainers import train_module

load_dotenv()


@hydra.main(config_path="../config", config_name="student", version_base="1.1")
def main(cfg):
    OmegaConf.resolve(cfg)
    print(cfg)
    train_module(cfg)


if __name__ == "__main__":
    main()
