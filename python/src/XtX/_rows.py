"""Bind local products to dense columns, structured terms or explicit row entries."""

from __future__ import annotations

import numpy as np

from . import _core
from ._numpy import floats
from ._options import n_threads

_MULT, _CROSSPROD, _QUAD, _FINITE, _DENSE = 0, 1, 3, 4, 5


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


def call(D, op, a=None, grp=None, G=1):
    from ._algebra import _jspec, _unsub

    parent, cols = _unsub(D)
    return _core.rows(op, _jspec(parent, cols), a, grp, G, n_threads())


def mult(x, B):
    """X B with a separate coefficient for every selected column, including repeats."""
    return _product(x, _MULT, column_major(B))


def crossprod(x, W, codes=None, G=1):
    """X' W. A unit response is implicit. Each group occupies successive columns."""
    return _product(x, _CROSSPROD, None if W is None else column_major(W), codes, G)


def conversion(parent):
    """Return unscaled sources for packing only if a numeric part needs conversion."""
    from ._algebra import DesignCombination

    parts = parent._parts if isinstance(parent, DesignCombination) else ((parent, parent._scale),)
    matrices = []
    convert = False
    for d, _ in parts:
        a = d._matrix_view() if d._scale is None else d._unscaled()._matrix_view()
        if a is not None:
            if a.shape != d.shape:
                raise ValueError("The stored matrix no longer matches the design dimensions.")
            convert |= not _ready(a)
        matrices.append(a)
    return (parts, matrices) if convert else None


def _product(x, op, W, codes=None, G=1):
    from ._algebra import DesignCombination, _unsub
    from ._design import Design, _take_scales

    parent, cols = _unsub(x)
    sources = conversion(parent)
    if sources is None:
        return call(x, op, W, codes, G)
    parts, matrices = sources
    if not x.n or not x.p:
        # An empty selection need not convert its nonempty parent.
        return call(Design(dense=np.empty(x.shape)), op, W, codes, G)

    # Convert complete rows for X B and diag(X V X'), complete columns for X' W.
    # No dot product is split across panels. Keep all scales on their
    # original operands, including the outer scale of a sum.
    by_row = op != _CROSSPROD
    size = x.n if by_row else x.p
    width = _core.block_rows(max(parent.p, x.p) if by_row else x.n)

    def panel(window):
        rows = window if by_row else slice(None)
        j = slice(None) if by_row else window
        columns = j if cols is None else cols[j]

        def block(i):
            a = matrices[i]
            if a is not None:
                data = a[rows, columns]
            elif by_row:
                data = parts[i][0]._fill_rows(rows.start, rows.stop)[:, columns]
            else:
                data = np.asarray(parts[i][0][:, columns])
            return Design(dense=column_major(data))

        left = block(0)
        if len(parts) == 1:
            left._scale = _take_scales(parent._scale, rows)
            return call(left, op, W, codes, G)
        right = left if matrices[0] is matrices[1] else block(1)
        pair = [(d, _take_scales(s, rows)) for d, (_, s) in zip((left, right), parts)]
        combo = DesignCombination(pair, _take_scales(parent._outer, rows), _checked=True)
        return call(combo, op, W, codes, G)

    if size <= width:
        return panel(slice(0, size))
    if op == _QUAD:
        out = np.empty(size)
    else:
        k = 1 if W is None or W.ndim == 1 else W.shape[1]
        out = np.empty((size, G * k), order="F")
    for i in range(0, size, width):
        window = slice(i, min(i + width, size))
        out[window] = panel(window)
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
    return _product(D, _QUAD, V)


def finite(D):
    """For each row, are all its entries finite?"""
    return call(D, _FINITE).astype(bool)
