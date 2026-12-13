"""Diagonals of products without the products (R: r/R/diagonals.R).

:func:`bilinear_diagonal` is diag(X V Y'), one value per row. In memory it goes through the row kernels of the C core (core/rows.c, shared with R): the entries of each row
of a design, or of the joint row of a combination (the two rows added before any product), are listed and
multiplied, so that nothing of size n x p is formed. A plain numeric matrix takes the dense computation; a column
subset that of its parent (padded with zeros).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _core
from ._algebra import _BLOCK, DesignColumns, DesignCombination, _Algebra, _check_rows, _terms
from ._design import Design, threads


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
