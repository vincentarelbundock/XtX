"""Bind local products to dense columns, structured terms or explicit row entries."""

from __future__ import annotations

import numpy as np

from . import _core
from ._numpy import floats
from ._options import n_threads

_MULT, _CROSSPROD, _QUAD, _FINITE, _DENSE, _GRAM_DIAG = 0, 1, 3, 4, 5, 6


def numeric(a, what="The operand"):
    """Delay casting plain numeric arrays. Subclasses may carry masks or conversion rules."""
    return a if type(a) is np.ndarray and a.dtype.kind in "biuf" else floats(a, what)


def _ready(a):
    return a.dtype == np.float64 and a.flags.f_contiguous and a.flags.aligned


def column_major(a):
    """Meet the native type, alignment and order in a single conversion."""
    if type(a) is np.ndarray and _ready(a):
        return a
    return np.require(numeric(a), dtype=np.float64, requirements=("F", "A"))


def dense_core(X):
    """A matrix as the kernels read a design: one numeric term."""
    n, p = X.shape
    return _core.Design(n, p, [(0, p, [("n", 0, column_major(X))])] if p else [])


def mult(x, B):
    """X B with a separate coefficient for every selected column, including repeats."""
    return call(x, _MULT, column_major(B))


def crossprod(x, W, codes=None, G=1):
    """X' W. A unit response is implicit. Each group occupies successive columns."""
    return call(x, _CROSSPROD, None if W is None else column_major(W), codes, G)


def call(x, op, a=None, grp=None, G=1):
    """Bind the ordinary row request once, splitting only conversion-bound products."""
    from ._algebra import _bind_product, _jspec, _needs_conversion, _unsub

    parent, cols = _unsub(x)
    threads = n_threads()

    def run(spec):
        return _core.rows(op, spec, a, grp, G, threads)

    if op in (_DENSE, _FINITE) or not _needs_conversion(parent):
        return run(_jspec(parent, cols))
    if not x.n or not x.p:
        # An empty selection need not convert its nonempty parent.
        return run(dense_core(np.empty(x.shape)))

    # Every panel contains complete dot products. Slice scales only for row panels.
    by_row = op in (_MULT, _QUAD)
    size = x.n if by_row else x.p
    width = _core.block_rows(max(parent.p, x.p) if by_row else x.n)

    for i in range(0, size, width):
        window = slice(i, min(i + width, size))
        spec = _bind_product(parent, cols, [], rows=window if by_row else None,
                             columns=None if by_row else window)
        panel = run(spec)
        if not i:
            if size <= width:
                return panel
            # Native rank and trailing dimensions include all grouped responses.
            out = np.empty((size, *panel.shape[1:]), order="F")
        out[window] = panel
        del spec, panel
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
    V = numeric(V, "`V`")
    if V.shape != (D.p, D.p):
        raise ValueError(f"`V` must be {D.p} x {D.p}.")
    V = column_major(V)
    # The native scan takes a C-contiguous array. This transpose is a view.
    if not _core.all_finite(V.T):
        raise ValueError("`V` must be finite.")
    if not D.n or not D.p:
        return np.zeros(D.n)
    return call(D, _QUAD, V)


def finite(D):
    """For each row, are all its entries finite?"""
    return call(D, _FINITE).astype(bool)
