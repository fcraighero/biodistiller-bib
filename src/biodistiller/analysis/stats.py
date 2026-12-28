"""Paired sign-flip test shared by the motif analyses."""
import numpy as np


def sign_flip(d: np.ndarray, n_mc: int = 200_000) -> float:
    """Two-sided sign-flip p for mean(d) = 0: exact up to 2^20 units, Monte Carlo above."""
    d = d[~np.isnan(d)]
    n, obs = len(d), abs(d.mean())
    if n <= 20:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.random.default_rng(0).choice([-1, 1], size=(n_mc, n))
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())
