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

_MULT, _CROSSPROD, _QUAD, _FINITE, _DENSE = 0, 1, 3, 4, 5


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


def crossprod(x, W, codes=None, G=1):
    """X' W. A unit response is implicit. Each group occupies successive columns."""
    from ._algebra import DesignCombination, _unsub
    from ._design import Design

    if W is not None:
        W = np.asfortranarray(W, dtype=np.float64)
    parent, cols = _unsub(x)
    parts = parent._parts if isinstance(parent, DesignCombination) else ((parent, parent._scale),)
    matrices = []
    convert = False
    for d, _ in parts:
        a = d._matrix_view() if d._scale is None else d._unscaled()._matrix_view()
        if a is not None:
            if a.shape != d.shape:
                raise ValueError("The stored matrix no longer matches the design dimensions.")
            convert |= a.dtype != np.float64 or not a.flags.f_contiguous or not a.flags.aligned
        matrices.append(a)
    if not convert or not x.n or not x.p:
        return call(x, _CROSSPROD, W, codes, G)

    # Convert a bounded panel of each distinct base, retaining every scale
    # and addition in order. The native result uses column-major order.
    width = _core.block_rows(x.n)

    def block(i, columns):
        a = matrices[i]
        data = a[:, columns] if a is not None else np.asarray(parts[i][0][:, columns])
        return Design(dense=np.require(data, dtype=np.float64, requirements=("F", "A")))

    def panel(j):
        columns = j if cols is None else cols[j]
        left = block(0, columns)
        if len(parts) == 1:
            left._scale = parent._scale
            return call(left, _CROSSPROD, W, codes, G)
        (_, s), (_, t) = parts
        right = left if matrices[0] is matrices[1] else block(1, columns)
        combo = DesignCombination([(left, s), (right, t)], parent._outer, _checked=True)
        return call(combo, _CROSSPROD, W, codes, G)

    if x.p <= width:
        return panel(slice(None))
    k = 1 if W is None or W.ndim == 1 else W.shape[1]
    out = np.empty((x.p, G * k), order="F")
    for j in range(0, x.p, width):
        out[j:j + width] = panel(slice(j, j + width))
    return out


def totals(x, codes=None, G=1, weights=None):
    """Column totals, indicator products and mean denominators share one checked transpose."""
    from ._design import Design

    vector = isinstance(x, np.ndarray) and x.ndim == 1
    if isinstance(x, np.ndarray):
        x = Design(dense=x[:, None] if vector else x.view())
    out = crossprod(x, weights, codes, G).T
    if vector:
        out = out[:, 0]
    return out[0] if codes is None else out


def mean(x, *, rows=False, codes=None, counts=None):
    """Retry infinite totals with an exact power-of-two weight before dividing."""
    width = int(x.p if rows else x.n)
    G = 1 if counts is None else len(counts)
    count = width if counts is None else counts[:, None]
    with np.errstate(over="ignore", invalid="ignore"):  # overflow or empty groups
        sums = x.sum(axis=1) if rows else totals(x, codes, G)
        out = sums / count
    retry = np.isinf(sums)
    if width and retry.any():
        # width * a <= 1, so the scaled sum of finite entries fits.
        # Keep all other cells, including subnormals, at their original scale.
        a = 2.0 ** -(width - 1).bit_length()
        weights = np.full(width, a)
        scaled = mult(x, weights)[:, 0] if rows else totals(x, codes, G, weights)
        np.divide(scaled, count * a, out=out, where=retry & np.isfinite(scaled))
    return out


def quad(D, V):
    """diag(X V X') for a finite p x p matrix V."""
    return call(D, _QUAD, np.asfortranarray(V, dtype=np.float64))


def finite(D):
    """For each row, are all its entries finite?"""
    return call(D, _FINITE).astype(bool)
