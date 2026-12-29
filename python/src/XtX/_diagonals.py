"""diag(X' W X), one value per column, without the product (R: r/R/diagonals.R).

In memory it goes through the row kernels of the C core (core/rows.c, shared with R): the entries of each row of a
design, or of the joint row of a combination (the two rows added before any product), are listed and multiplied, so
that nothing of size n x p or p x p is formed. A plain numeric matrix takes the dense computation; a column subset
that of its parent, at its columns.
"""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np

from . import _core
from ._algebra import DesignColumns, DesignCombination, _Algebra, _terms
from ._design import Design, _as_weights
from ._options import n_threads
from ._graph import record
from ._numpy import unwrap

_GRAM_DIAG = 7


def _is_design(x: Any) -> bool:
    return isinstance(x, (Design, _Algebra))


def _side(x: Any) -> tuple:
    """A design or a combination without an outer scale as the joint design of the kernels: (terms, scale, terms2,
    scale2)."""
    if isinstance(x, DesignCombination):
        (d1, s1), (d2, s2) = x._parts
        return _terms(d1), s1, _terms(d2), s2
    s = x._scale
    if s is not None:
        s = np.ascontiguousarray(np.broadcast_to(np.asarray(s, dtype=np.float64), (x.n,)))
    return _terms(x._unscaled()), s, None, None


@record
def gram_diagonal(x: Any, *, weights: Any = None) -> Any:
    """diag(X' diag(weights) X): the weighted sums of squares of the columns, ``(w[:, None] * X**2).sum(0)``.

    p values in the order of the columns, computed without forming X or the p x p Gram matrix: memory of order p
    (per thread) instead of p², and work of order the number of non-zero entries. For column norms, the scaling of
    columns, diagonal (Jacobi) preconditioners, ridge penalties and coordinate descent, and to find the columns with
    no weight.

    Each row's entries are listed (for an indicator, its one; for a numeric variable times an indicator, the
    variable at the level; for other contrasts, their values), and the row's weight times each entry squared is
    added to its column. A design with scaled rows, ``s * D``, gives the squares of the scaled entries (weights
    ``s**2 w``); a :class:`DesignCombination`, ``D1 - D0``, those of its rows, added before they are squared; a
    :class:`DesignColumns`, its parent's values at the columns; a numeric matrix, the dense computation. Weights can
    be negative or zero, and a result is then not necessarily positive. ``w x**2`` is formed without an intermediate
    overflow or underflow where it is representable, as in ``crossprod(weights=)``; NaN and Inf give those of the
    dense computation (a non-finite weight meets the zeros of its row).

    Remote designs: one scan, the sums by cell of the factors of each term of ``w`` times the squared product of its
    numeric variables, then the squared contrasts; ``weights`` is a column or SQL expression of the table, or a
    column of the design, and the scale of a :class:`RemoteScaled` multiplies it by ``s**2``.
    """
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    x = unwrap(x)
    if isinstance(x, RemoteScaled):
        return _remote_gram_diag(x._base, x._weights(weights), x._s)
    if isinstance(x, RemoteDesign):
        return _remote_gram_diag(x, weights)
    if isinstance(x, DesignColumns):
        return gram_diagonal(x._parent, weights=weights)[x._cols]
    if not _is_design(x):
        X = np.asarray(x, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("`x` must be a design or a matrix.")
        w = _as_weights(weights, X.shape[0])
        return np.sum(X * X if w is None else X * (w[:, None] * X), axis=0)
    w = _as_weights(weights, x.n)
    if x.p == 0:
        return np.zeros(0)
    if isinstance(x, DesignCombination) and x._outer is not None:
        if x._fold(weights=w):
            w = _core.scale_product(x._outer, x._outer, w)
            x = DesignCombination(list(x._parts), _checked=True)
        else:
            x = x._distributed()
    if isinstance(x, Design):
        out = _struct_gram_diag(x, w)
        if out is not None:
            return out
    t, s, t2, s2 = _side(x)
    if t2 is None:
        return _core.rows(_GRAM_DIAG, x.n, x.p, t, w, None, 1, n_threads(), s)
    return _core.rows(_GRAM_DIAG, x.n, x.p, t, w, None, 1, n_threads(), s, t2, s2)


def _squared_terms(D: Design) -> list:
    """The core terms of the "squared" design: numeric variables and contrasts squared entry by entry (an index map
    is its own square). Each column of a design is one product of its components' values, so the column of the
    squared design is the square of the column."""
    out = []
    for off, count, comps in D._core_terms():
        sq = []
        for c in comps:
            if c[0] == "f":
                con = c[4] if isinstance(c[4], tuple) else np.asfortranarray(c[4] * c[4])
                sq.append(c[:4] + (con,))
            else:
                v = np.asarray(c[2], dtype=np.float64)
                sq.append((c[0], c[1], np.asfortranarray(v * v)))
        out.append((off, count, sq))
    return out


def _struct_gram_diag(x: Design, w: np.ndarray | None) -> np.ndarray | None:
    """The column sums of the squared design weighted by s^2 w, by the structured kernels (cell sums, then the
    squared contrasts), or None when they decline: the squared variables, the scales or the weights out of their
    bounds (as for X'y), or a sum that is not finite."""
    if x._structure is None or not x.structured:
        return None
    s = x._scale
    if not _core.can_fold(s, None, None, None, w):
        return None
    terms = _squared_terms(x._unscaled())
    if not _core.struct_ok(x.n, x.p, terms, x._structure.nvar, _core.TABLE_CAP):
        return None
    ww = None
    if s is not None or w is not None:
        ww = w if s is None else _core.scale_product(s, s, w)
        ww = np.asfortranarray(np.broadcast_to(ww, (x.n,)).reshape(x.n, 1))
    out = np.asarray(_core.contract_xty(x.n, x.p, terms, ww, n_threads()), dtype=np.float64).reshape(-1)
    return out if _core.all_finite(out) else None


def _remote_gram_diag(D: Any, w: Any, scale: Any = None) -> np.ndarray:
    """The column sums (not compressed) of the "squared" design, whose parts have their numeric products squared
    and their contrasts squared entry by entry. Two parts of a term never share a column (each writes the columns of
    its own numeric product), so the square of a column is the square of its one part: no cross terms."""
    from ._remote_columns import RemoteColumn

    terms = D._terms
    sq = [t[:6] + ([c if c is None or isinstance(c, tuple) else np.asfortranarray(c * c) for c in t[6]]
                   if t[6] is not None else None,) + t[7:] for t in terms]
    # Square just the contrasts. The Gram generator forms each scaled
    # numeric square in SQL, preserving its weight as a separate operand.
    squared = copy(D)
    squared._terms = sq
    if isinstance(w, RemoteColumn) and w._design is D:
        w = copy(w)
        w._design = squared
    if scale is not None:
        scale = copy(scale)
        scale._design = squared
    with squared._using(w, scale):
        s = None if scale is None else squared._expr(scale, "scale")
        out = np.asarray(squared._colsums_by(None, w, False, diagonal=True, scale=s), dtype=np.float64)
    if squared._n is not None:
        D._remember_n(squared._n)
    return out
