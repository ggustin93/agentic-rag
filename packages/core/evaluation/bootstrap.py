"""Percentile bootstrap over queries (numpy only), plain and paired.

The resampled query indices depend only on (n, n_resamples, seed). Two metric vectors computed over
the same queries are therefore resampled identically, which is what makes the paired difference
valid: use the same seed and the same query order for every configuration you compare.
"""

import numpy as np
from numpy.typing import ArrayLike

N_RESAMPLES = 10_000
SEED = 0


def bootstrap_ci(
    values: ArrayLike, n_resamples: int = N_RESAMPLES, seed: int = SEED, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean of `values` with a (1 - alpha) percentile bootstrap interval: (mean, low, high)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    idx = np.random.default_rng(seed).integers(0, v.size, size=(n_resamples, v.size))
    low, high = np.percentile(v[idx].mean(axis=1), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(low), float(high)


def paired_bootstrap_ci(
    a: ArrayLike,
    b: ArrayLike,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Mean of a - b (same queries, same order) with a paired percentile bootstrap interval."""
    return bootstrap_ci(
        np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n_resamples, seed, alpha
    )
