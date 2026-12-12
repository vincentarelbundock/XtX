"""The row-entry kernels of the C core, for designs the structured kernels
decline (a value that is not finite, or magnitudes that regrouping the
products could overflow).

Each row of the design is listed as its non-zero columns with their values,
computed with the multiplications of formulaic's dense fill, so that the
results are those of the dense matrix, with its NaN and Inf semantics (0 *
Inf is NaN), without forming it. Only designs described by their terms have
rows to list; a dense design is its own matrix.
"""

from __future__ import annotations

import numpy as np

from . import _core

_MULT, _CROSSPROD, _GRAM, _QUAD, _FINITE, _RESPONSE = range(6)


def _call(D, op, a=None, grp=None, G=1):
    return _core.rows(op, D.n, D.p, D._core_terms(), a, grp, G, D._threads(), D._scale)


def mult(D, B):
    """X B for a p x K matrix B (any values)."""
    return _call(D, _MULT, np.asfortranarray(B, dtype=np.float64))


def crossprod(D, W, codes=None, G=1):
    """X' W for an n x K matrix W (any values); with `codes` (1-based, one
    per row), sums within the G groups: p x (K G), column k + K g."""
    return _call(D, _CROSSPROD, np.asfortranarray(W, dtype=np.float64), codes, G)


def gram(D, w=None):
    """X' diag(w) X (p x p)."""
    return _call(D, _GRAM, None if w is None else np.ascontiguousarray(w, dtype=np.float64))


def quad(D, V):
    """diag(X V X') for a finite p x p matrix V."""
    return _call(D, _QUAD, np.asfortranarray(V, dtype=np.float64))


def finite(D):
    """For each row, are all its entries finite?"""
    return _call(D, _FINITE).astype(bool)


def response(D, w, z):
    """X' diag(w) z without rounding w*z first."""
    return _call(D, _RESPONSE, np.array([w, z]).T)


def dense_weighted_gram(X, w, threads):
    """Treat a dense block as one numeric term to share the row product."""
    n, p = X.shape
    if not n or not p:
        return np.zeros((p, p))
    terms = [(0, p, [("n", 0, np.asfortranarray(X))])]
    return _core.rows(_GRAM, n, p, terms, w, None, 1, threads)
