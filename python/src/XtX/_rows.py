"""Row-entry kernels for designs and combinations.

Each row of the design is listed as its non-zero columns with their values,
computed with the multiplications of formulaic's dense fill, so that the
results are those of the dense matrix, with its NaN and Inf semantics (0 *
Inf is NaN), without forming it. A dense design supplies one numeric term.
"""

from __future__ import annotations

import numpy as np

from . import _core
from ._options import n_threads

_MULT, _CROSSPROD, _QUAD, _FINITE = 0, 1, 3, 4


def dense_core(X):
    """A matrix as the kernels read a design: one numeric term."""
    n, p = X.shape
    return _core.Design(n, p, [(0, p, [("n", 0, np.asfortranarray(X, dtype=np.float64))])] if p else [])


def call(D, op, a=None, grp=None, G=1):
    from ._algebra import _jspec, _unsub

    parent, cols = _unsub(D)
    return _core.rows(op, _jspec(parent, cols), a, grp, G, n_threads())


def mult(D, B):
    """X B with one row of B per selected column, including repeats."""
    return call(D, _MULT, np.asfortranarray(B, dtype=np.float64))


def crossprod(D, W, codes=None, G=1):
    """X' W for an n x K matrix W (any values); with `codes` (1-based, one
    per row), sums within the G groups: p x (K G), column k + K g."""
    return call(D, _CROSSPROD, np.asfortranarray(W, dtype=np.float64), codes, G)


def group_sums(D, codes, G, weights):
    """Weight each row after resolving its scales and any combination."""
    w = np.ones((D.n, 1)) if weights is None else weights.reshape(-1, 1)
    return crossprod(D, w, np.ascontiguousarray(codes, dtype=np.int32), G).T


def quad(D, V):
    """diag(X V X') for a finite p x p matrix V."""
    return call(D, _QUAD, np.asfortranarray(V, dtype=np.float64))


def finite(D):
    """For each row, are all its entries finite?"""
    return call(D, _FINITE).astype(bool)
