"""Diagonals of products without the products (R: r/R/diagonals.R).

:func:`bilinear_diagonal` is diag(X V Y'), one value per row, and :func:`gram_diagonal` diag(X' W X), one value per
column. In memory both go through the row kernels of the C core (core/rows.c, shared with R): the entries of each row
of a design, or of the joint row of a combination (the two rows added before any product), are listed and
multiplied, so that nothing of size n x p or p x p is formed. A plain numeric matrix takes the dense computation; a
column subset that of its parent (padded with zeros, or at its columns).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _core
from ._algebra import _BLOCK, DesignColumns, DesignCombination, _Algebra, _check_rows, _terms
from ._design import Design, _as_weights, threads

_GRAM_DIAG = 7


def _is_remote(x: Any) -> bool:
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    return isinstance(x, (RemoteDesign, RemoteScaled))


def _is_design(x: Any) -> bool:
    return isinstance(x, (Design, _Algebra))


def _side(x: Any, V: np.ndarray | None = None):
    """A design or a combination as the joint design of the kernels: (terms, scale, terms2, scale2, outer), with
    `outer` a row scale to apply to the result (or None). The outer scale of a combination is applied afterwards
    when that is safe for the operand V (as for quadratic_diagonal()), else moved into the operands."""
    if isinstance(x, DesignCombination):
        outer = None
        if x._outer is not None:
            if V is not None and x._fold(V):
                outer = x._outer
            else:
                x = x._distributed()
        (d1, s1), (d2, s2) = x._parts
        return _terms(d1), s1, _terms(d2), s2, outer
    s = x._scale
    if s is not None:
        s = np.ascontiguousarray(np.broadcast_to(np.asarray(s, dtype=np.float64), (x.n,)))
    return _terms(x._unscaled()), s, None, None, None


def _dense_rows(x: Any, r: np.ndarray) -> np.ndarray:
    return np.asarray(x[r], dtype=np.float64) if _is_design(x) else x[r]


def _pad_rows(x: DesignColumns, V: np.ndarray) -> np.ndarray:
    """The rows of V of the selected columns as those of the parent: zero for the other columns, summed over a
    repeated column."""
    out = np.zeros((x._parent.p, V.shape[1]))
    np.add.at(out, x._cols, V)
    return out


def bilinear_diagonal(x: Any, V: Any, y: Any) -> Any:
    """diag(X V Y') for two designs with the same rows: ``((X @ V) * Y).sum(1)``.

    For the Jacobians of two predictions and the covariance of the coefficients, these are the covariances of the
    two predictions, row by row (the cross term of the delta method for a ratio or a difference of predictions),
    computed without forming X, Y or the n x n matrix. :func:`quadratic_diagonal` is the case ``y = x``:
    ``bilinear_diagonal(x, V, x)`` returns ``quadratic_diagonal(x, V)``.

    ``V`` has ``x.shape[1]`` rows and ``y.shape[1]`` columns and must be finite; it is never assumed symmetric. The
    columns of ``x`` and ``y`` may differ (other formulas, other contrasts); the rows must correspond: the same
    number of rows and, when both designs know them, the same positions of their rows in their data and equal row
    indexes (the checks of ``D1 - D0``, without those of the columns). Each of ``x`` and ``y`` can be a
    :class:`Design` (possibly with scaled rows), a :class:`DesignCombination`, a :class:`DesignColumns` or a numeric
    matrix. The entries of each row are listed and multiplied (the rows of a combination are added first), with the
    NaN and Inf of the dense computation; the result agrees with it up to rounding.

    Remote designs: ``x`` and ``y`` must be the same :class:`RemoteDesign`, possibly with scaled rows
    (:class:`RemoteScaled`); with the singular value decomposition V = U S W', the result is the lazy column
    ``sum_k s_k (X u_k) (Y w_k)`` (a :class:`RemoteColumn`). Other remote combinations raise
    ``NotImplementedError``.

    Examples
    --------
    >>> import pandas as pd, numpy as np, XtX
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
    >>> D1 = XtX.design_matrix("~ x * f", d)
    >>> D2 = XtX.design_matrix("~ x + C(f, Sum)", d)
    >>> V = np.arange(12.0).reshape(4, 3)
    >>> XtX.bilinear_diagonal(D1, V, D2)
    array([ 15.,  60.,  65., 236.])
    >>> bool(np.allclose(XtX.bilinear_diagonal(D1, V, D2), ((np.asarray(D1) @ V) * np.asarray(D2)).sum(1)))
    True
    """
    if _is_remote(x) or _is_remote(y):
        return _remote_bilinear(x, V, y)
    if not _is_design(x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("`x` must be a design or a matrix.")
    if not _is_design(y):
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 2:
            raise ValueError("`y` must be a design or a matrix.")
    V = np.asarray(V, dtype=np.float64)
    p1, p2 = x.shape[1], y.shape[1]
    if V.shape != (p1, p2):
        raise ValueError(f"`V` must be {p1} x {p2}.")
    if not np.all(np.isfinite(V)):
        raise ValueError("`V` must be finite.")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"`x` and `y` must have the same rows: they have {x.shape[0]} and {y.shape[0]}.")
    _check_rows(_row_design(x), _row_design(y))
    return _bilinear(x, V, y)


def _row_design(x: Any) -> Any:
    """The design whose rows a design, a combination or a subset has (None for a matrix)."""
    if isinstance(x, DesignColumns):
        return _row_design(x._parent)
    if isinstance(x, DesignCombination):
        return x._parts[0][0]
    return x if isinstance(x, Design) else None


def _bilinear(x: Any, V: np.ndarray, y: Any) -> np.ndarray:
    from ._design import quadratic_diagonal

    if x is y:
        return np.asarray(quadratic_diagonal(x, V), dtype=np.float64)
    if isinstance(x, DesignColumns) or isinstance(y, DesignColumns):
        return _sub_bilinear(x, V, y)
    # (X V, then its product with the entries of Y: the order, and so the NaN of 0 * Inf, of ((X @ V) * Y).sum(1))
    if not _is_design(y):
        with np.errstate(all="ignore"):
            return np.sum(np.asarray(x @ V) * y, axis=1)
    if not _is_design(x):  # (a matrix: one numeric term of the kernels)
        x = Design(dense=np.asfortranarray(x), names=[f"x{j}" for j in range(x.shape[1])])
    if x.n == 0:
        return np.zeros(0)
    if x.p == 0 or y.p == 0:
        return np.zeros(x.n)
    Vf = np.asfortranarray(V)
    ta, sa, ta2, sa2, oa = _side(x, Vf)
    tb, sb, tb2, sb2, ob = _side(y, Vf)
    out = _core.rows_bilinear(x.n, x.p, ta, sa, ta2, sa2, y.p, tb, sb, tb2, sb2, Vf, threads())
    if oa is not None:
        out = oa * out
    if ob is not None:
        out = ob * out
    return out


def _sub_bilinear(x: Any, V: np.ndarray, y: Any) -> np.ndarray:
    """With a column subset on either side (as DesignColumns._quad): the parents' with V padded by zeros, the rows
    where a parent is not finite (its zeros would meet an Inf) from their dense rows; every row so when summing the
    entries of V over a repeated column could overflow or lose a NaN."""
    sx, sy = isinstance(x, DesignColumns), isinstance(y, DesignColumns)
    n = x.shape[0]
    if (sx and x._dense_only(V, quad=True)) or (sy and y._dense_only(V, quad=True)):
        out, rows = np.empty(n), np.arange(n)
    else:
        Vp = V
        if sx:
            Vp = _pad_rows(x, Vp)
        if sy:
            Vp = _pad_rows(y, Vp.T).T
        out = np.array(_bilinear(x._parent if sx else x, Vp, y._parent if sy else y), dtype=np.float64)
        rows = np.union1d(x._bad(True) if sx else np.zeros(0, dtype=np.intp),
                          y._bad(True) if sy else np.zeros(0, dtype=np.intp)).astype(np.intp)
    pmax = max(x._parent.p if sx else x.shape[1], y._parent.p if sy else y.shape[1], 1)
    step = max(1, (_BLOCK // 4) // pmax)
    for k in range(0, len(rows), step):
        r = rows[k:k + step]
        out[r] = np.sum((_dense_rows(x, r) @ V) * _dense_rows(y, r), axis=1)
    return out


def _remote_bilinear(x: Any, V: Any, y: Any) -> Any:
    from ._remote_columns import RemoteColumn, _rowsums
    from ._remote_scaled import RemoteScaled

    msg = ("bilinear_diagonal() of remote designs needs `x` and `y` from the same remote design (possibly with "
           "scaled rows).")
    if not (_is_remote(x) and _is_remote(y)):
        raise NotImplementedError(msg)
    bx = x._base if isinstance(x, RemoteScaled) else x
    by = y._base if isinstance(y, RemoteScaled) else y
    if bx is not by:
        raise NotImplementedError(msg)
    V = np.asarray(V, dtype=np.float64)
    if V.shape != (x.p, y.p):
        raise ValueError(f"`V` must be {x.p} x {y.p}.")
    if not np.all(np.isfinite(V)):
        raise ValueError("`V` must be finite.")
    out = None
    if V.size:
        U, s, Wt = np.linalg.svd(V, full_matrices=False)
        keep = np.flatnonzero(s > 0)
        if keep.size:
            P = x @ (U[:, keep] * s[keep])
            Q = y @ Wt[keep].T
            out = _rowsums(P * Q)
    if out is None:
        out = RemoteColumn(bx, ["CAST(0 AS DOUBLE)"], (), vec=True)
    out._label = [".bilinear"]
    return out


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

    Examples
    --------
    >>> import pandas as pd, numpy as np, XtX
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
    >>> D = XtX.design_matrix("~ x * f", d)
    >>> XtX.gram_diagonal(D)
    array([ 4., 30.,  2., 20.])
    >>> w = np.array([1.0, -1.0, 2.0, 0.5])
    >>> bool(np.allclose(XtX.gram_diagonal(D, weights=w), np.diag(D.crossprod(weights=w))))
    True
    """
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    if isinstance(x, RemoteScaled):
        return _remote_gram_diag(x._base, x._times(weights, 2))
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
            w = x._outer**2 * (1.0 if w is None else w)
            x = DesignCombination(list(x._parts), _checked=True)
        else:
            x = x._distributed()
    if isinstance(x, Design):
        out = _struct_gram_diag(x, w)
        if out is not None:
            return out
    t, s, t2, s2, _ = _side(x)
    if t2 is None:
        return _core.rows(_GRAM_DIAG, x.n, x.p, t, w, None, 1, threads(), s)
    return _core.rows(_GRAM_DIAG, x.n, x.p, t, w, None, 1, threads(), s, t2, s2)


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
    if s is not None and not _core.safe_scale(s):
        return None
    if w is not None and not _core.in_range(w, 1e-100, 1e100):
        return None
    terms = _squared_terms(x._unscaled())
    if not _core.struct_ok(x.n, x.p, terms, x._structure.nvar, float(2**23)):
        return None
    ww = None
    if s is not None or w is not None:
        ww = (1.0 if s is None else np.asarray(s, dtype=np.float64)**2) * (1.0 if w is None else w)
        ww = np.asfortranarray(np.broadcast_to(ww, (x.n,)).reshape(x.n, 1))
    out = np.asarray(_core.contract_xty(x.n, x.p, terms, ww, threads()), dtype=np.float64).reshape(-1)
    return out if _core.all_finite(out) else None


def _remote_gram_diag(D: Any, w: Any) -> np.ndarray:
    """The column sums (not compressed) of the "squared" design, whose parts have their numeric products squared
    and their contrasts squared entry by entry. Two parts of a term never share a column (each writes the columns of
    its own numeric product), so the square of a column is the square of its one part: no cross terms."""
    terms, desc, mode = D._terms, D._desc, D.__dict__.get("compress", None)
    sq = [t[:6] + ([c if c is None or isinstance(c, tuple) else np.asfortranarray(c * c) for c in t[6]]
                   if t[6] is not None else None,) + t[7:] for t in terms]
    d = list(desc)
    d[9] = [list(m) + list(m) for m in d[9]]
    # (in place, so that the columns of D are still its own; never compressed: the cells give X, not its squares)
    D._terms, D._desc, D.compress = sq, tuple(d), False
    try:
        return np.asarray(D._colsums(None, w, False), dtype=np.float64)
    finally:
        D._terms, D._desc = terms, desc
        if mode is None:
            del D.compress
        else:
            D.compress = mode
