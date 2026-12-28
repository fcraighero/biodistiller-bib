"""Read the ACGT matrices used for annotation, analysis and plotting."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALPHABET = "ACGT"


@dataclass
class PWMFile:
    path: Path
    pwm: np.ndarray
    n_windows: np.ndarray
    running_max: np.ndarray
    alphabet: str = ALPHABET


def read_pwm(path: str | Path) -> PWMFile:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if "alphabet" not in z or z["alphabet"].item() != ALPHABET:
            raise ValueError(f"{path}: expected alphabet={ALPHABET}")
        pwm = z["pwm"]
        windows, maximum = z["n_windows"], z["running_max"]
        if pwm.ndim != 3 or pwm.shape[-1] != 4 or not np.isfinite(pwm).all():
            raise ValueError(f"{path}: expected finite (filters, width, 4) matrix")
        if (windows.shape != (len(pwm),) or maximum.shape != windows.shape
                or not np.isfinite(maximum).all() or windows.dtype.kind not in "iu"
                or np.any(windows <= 0)):
            raise ValueError(f"{path}: invalid window counts or activation maxima")
    return PWMFile(path, pwm, windows, maximum)


def ic_per_filter(pwm: np.ndarray) -> np.ndarray:
    """Mean Shannon information content in bits per position for each filter."""
    p = np.clip(pwm, 1e-12, 1.0)
    p = p / p.sum(axis=2, keepdims=True)
    ic = 2.0 + (p * np.log2(p)).sum(axis=2)      # bits per position
    return ic.mean(axis=1)
