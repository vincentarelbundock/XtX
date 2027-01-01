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
    """X' W, with None for a column of ones. Groups occupy successive blocks of columns."""
    if W is not None:
        W = np.asfortranarray(W, dtype=np.float64)
    return call(D, _CROSSPROD, W, codes, G)


def totals(x, codes=None, G=1, weights=None):
    """Column totals, indicator products and mean denominators share one checked transpose."""
    from ._algebra import _unsub
    from ._design import Design
    from ._plan import primitive

    vector = isinstance(x, np.ndarray) and x.ndim == 1
    if isinstance(x, np.ndarray):
        x = Design(dense=x[:, None] if vector else x.view())
    groups = () if codes is None else (codes, int(G))

    def total(d):
        result = primitive(d, "transpose", 1.0 if weights is None else weights, groups=groups)
        if result is None:
            # Selections, scales and sums of designs resolve their row entries
            # before applying a separate weight. Unit weights need no array.
            return crossprod(d, weights, codes, G).T
        return result.reshape(G, d.p)

    parent, cols = _unsub(x)
    a = parent._matrix_view() if isinstance(parent, Design) else None
    if a is not None and a.shape != parent.shape:
        raise ValueError("The stored matrix no longer matches the design dimensions.")
    if not x.n or not x.p:
        out = np.zeros((G, x.p))
    elif a is None or (a.dtype == np.float64 and a.flags.f_contiguous and a.flags.aligned):
        out = total(x)
    else:
        # Convert at most one dense block or one whole column at a time.
        width = _core.block_rows(x.n)

        def panel(j):
            data = a[:, j if cols is None else cols[j]]
            return total(Design(dense=np.require(data, dtype=np.float64, requirements=("F", "A"))))

        if x.p <= width:
            out = panel(slice(None))
        else:
            out = np.empty((G, x.p))
            for j in range(0, x.p, width):
                out[:, j:j+width] = panel(slice(j, j+width))
    if vector:
        out = out[:, 0]
    return out[0] if codes is None else out


def quad(D, V):
    """diag(X V X') for a finite p x p matrix V."""
    return call(D, _QUAD, np.asfortranarray(V, dtype=np.float64))


def finite(D):
    """For each row, are all its entries finite?"""
    return call(D, _FINITE).astype(bool)
