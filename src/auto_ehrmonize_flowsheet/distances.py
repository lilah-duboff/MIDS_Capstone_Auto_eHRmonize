"""
distances.py
------------
Distance / similarity functions used for value-distribution matching.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as _sk_cosine


def cosine_sim_sklearn(a, b) -> float:
    """Cosine similarity in [-1, 1]. Higher → more similar."""
    a = np.asarray(a, dtype=float).reshape(1, -1)
    b = np.asarray(b, dtype=float).reshape(1, -1)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return np.nan
    return float(_sk_cosine(a, b)[0, 0])


def wasserstein_1d_distance(a, b) -> float:
    """Wasserstein-1 (Earth Mover's) distance for two 1-D sample arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if a.size == 0 or b.size == 0:
        return np.nan

    a = np.sort(a)
    b = np.sort(b)

    n, m = a.size, b.size
    grid_size = max(n, m)
    u = (np.arange(1, grid_size + 1) - 0.5) / grid_size

    qa = np.interp(u, (np.arange(n) + 0.5) / n, a)
    qb = np.interp(u, (np.arange(m) + 0.5) / m, b)

    return float(np.mean(np.abs(qa - qb)))
