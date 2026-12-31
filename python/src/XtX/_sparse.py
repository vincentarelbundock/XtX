"""Weighted cross-tabulations for grouping matrices."""

from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class WeightedGroups:
    group: object
    weights: object


def divide(x, d):
    """Scale only stored cells, dividing directly even for tiny nonzero d."""
    from scipy.sparse import issparse

    if issparse(x) and isinstance(d, np.ndarray) and d.shape == (x.shape[0], 1):
        if np.any(~np.isfinite(d) | (d == 0)):
            raise ValueError("Group weight totals must be finite and nonzero.")
        result = x.tocoo(copy=True)
        result.data = result.data / d[result.row, 0]
        return result.tocsr()
    return x / d
