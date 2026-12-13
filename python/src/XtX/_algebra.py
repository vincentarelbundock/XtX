"""Arithmetic on designs and column subsets (ports of r/R/algebra.R and
r/R/subcols.R).

``D1 - D0`` (and ``s1 * D1 - s0 * D0``) is a :class:`DesignCombination`:
row i is ``s1[i] x1_i + s2[i] x2_i``. Its products go through the joint-row
kernels of the C core (core/rows.c, shared with R), which list the non-zero
entries of the two rows, add them column by column, and multiply: the
difference of two rows is formed before any product, so identical entries
cancel exactly and a quadratic form has its cross terms. Nothing of size
n x p is formed. A design made from a numeric matrix enters the kernels as
one numeric term. Terms with the same values in both designs and scales that
cancel (s2 = -s1) have joint entries that are exactly +0: they are left out
of the products when that cannot change a bit of the result
(DesignCombination._skip).

``D[:, j]`` is a :class:`DesignColumns`: the parent and the positions of its
columns. Results that are column by column (``.T @``, ``crossprod``, column
sums) are those of the parent at the columns; products that mix the columns
of a row (``@``, :func:`quadratic_diagonal`, row sums) take coefficients
padded with zeros, and the rows where a column left out is not finite (0 *
Inf is NaN) are computed from their dense rows, found once and kept.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _core
from ._design import Design, _as_float_matrix, _as_weights, _reduction_axis, _row_positions, threads

_MULT, _CROSSPROD, _GRAM, _QUAD, _FINITE, _RESPONSE, _DENSE = range(7)
# Rows per block when a column subset forms its dense matrix (about 8 MiB of its parent's).
_BLOCK = 2**20


# ----------------------------------------------------------------------
# The parts of a combination and their checks
# ----------------------------------------------------------------------


def _terms(D: Design) -> list:
    """The core terms of an unscaled design; a dense design is one numeric term."""
    if D._structure is not None:
        return D._core_terms()
    t = D._cache.get("dense_terms")
    if t is None:
        X = np.asfortranarray(D._dense, dtype=np.float64)
        t = [(0, D.p, [("n", 0, X)])] if D.p else []
        if not D._shared:  # (storage the caller can change is read again)
            D._cache["dense_terms"] = t
    return t


def _shared_storage(x: Any) -> bool:
    """Does a design, a combination or a subset read dense storage that the caller can change?"""
    if isinstance(x, DesignColumns):
        return _shared_storage(x._parent)
    if isinstance(x, DesignCombination):
        return any(_shared_storage(d) for d, _ in x._parts)
    return x._dense is not None and x._shared


def _bounded(x: Any) -> bool:
    """Are the entries of a design or a combination, and their row scales, within the range where products
    can be regrouped (scales applied after a product, coefficients of repeated columns summed) without
    overflow, underflow or a change of NaN? A structured design (its variables within the structured
    kernels' bounds) or a dense one with non-zero magnitudes in [1e-100, 1e100], with safe scales."""
    if isinstance(x, DesignCombination):
        return (all(_bounded(d) and (sc is None or _core.safe_scale(sc)) for d, sc in x._parts)
                and (x._outer is None or _core.safe_scale(x._outer)))
    if x._scale is not None and not _core.safe_scale(x._scale):
        return False
    if x._structure is not None:
        return x.structured
    ok = x._cache.get("bounded")
    if ok is None:
        ok = _core.in_range(np.ascontiguousarray(x._dense, dtype=np.float64), 1e-100, 1e100)
        if not x._shared:
            x._cache["bounded"] = ok
    return ok


def _scale_range(x: Any) -> tuple:
    """The smallest and largest non-zero magnitudes of the row scales of a design or a combination (the
    outer scale times each operand's), 1 for none."""
    def rng(s):
        a = np.abs(np.asarray(s, dtype=np.float64))
        a = a[a != 0]
        return (a.min(), a.max()) if a.size else (1.0, 1.0)
    if isinstance(x, DesignCombination):
        lo, hi = np.inf, 0.0
        o = (1.0, 1.0) if x._outer is None else rng(x._outer)
        for _, sc in x._parts:
            r = (1.0, 1.0) if sc is None else rng(sc)
            lo, hi = min(lo, r[0] * o[0]), max(hi, r[1] * o[1])
        return lo, hi
    return (1.0, 1.0) if x._scale is None else rng(x._scale)


def _parts(x: Any) -> list:
    """A design or a combination as a list of (unscaled design, row scale or None)."""
    if isinstance(x, DesignCombination):
        return list(x._distributed()._parts)
    from ._remote import RemoteDesign

    if isinstance(x, RemoteDesign):
        raise TypeError("Arithmetic between designs needs designs in memory, not remote ones.")
    if isinstance(x, Design):
        return [(x._unscaled(), x._scale)]
    raise TypeError("`+` and `-` need two designs (a design, a scaled design or a combination of two).")


def _positions(D: Design) -> np.ndarray | None:
    """The positions in its data of the rows of a design (rows kept by na_action, then D[i]), or None."""
    src = D._src
    if src is None:
        return None
    kept, sel = src[1], src[2]
    return np.asarray(kept if sel is None else kept[sel])


def _same_spec(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:  # (an equality that numpy arrays make ambiguous)
        return repr(a) == repr(b)


def _bits(x: np.ndarray) -> np.ndarray:
    return x.view(np.uint64 if x.dtype.itemsize == 8 else np.uint32)


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Do two arrays hold the same bits (the same values, +0 and -0 apart)?"""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a is b or (a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
                  and a.strides == b.strides):
        return True
    a, b = np.ravel(a, order="K"), np.ravel(b, order="K")
    if a.dtype.kind == "f":
        a, b = _bits(a), _bits(b)
    return bool(np.array_equal(a[:256], b[:256]) and np.array_equal(a, b))


# Entries and scale products below this bound cannot overflow (as SAFE_BOUND in core/rows.c).
_SAFE = np.finfo(np.float64).max / 16


def _comp_bound(c: tuple) -> float:
    """max(1, the largest magnitude) of a term's component, or inf when one of its values is not finite
    (or a factor code is missing)."""
    if c[0] == "n":
        x = np.asarray(c[2], dtype=np.float64)
        if not x.size:
            return 1.0
        lo, hi = float(x.min()), float(x.max())  # (NaN if one is)
        return max(1.0, -lo, hi) if np.isfinite(lo) and np.isfinite(hi) else np.inf
    # ("f", var, codes, logical, contrast): level = code - 1 + logical, in 0 .. rows of the contrast - 1
    codes, lo = np.asarray(c[2]), 0 if c[3] else 1
    if isinstance(c[4], tuple):  # (index map, columns): entries 0 and 1 (xtx#1qr7)
        rows = len(c[4][0])
        if codes.size and (int(codes.min()) < lo or int(codes.max()) >= lo + rows):
            return np.inf
        return 1.0
    cm = np.asarray(c[4], dtype=np.float64)
    if not _core.all_finite(np.ravel(cm)) or codes.size and (int(codes.min()) < lo
                                                            or int(codes.max()) >= lo + cm.shape[0]):
        return np.inf
    return max(1.0, float(np.abs(cm).max())) if cm.size else 1.0


def _same_comp(cu: tuple, cv: tuple) -> bool:
    if cu[0] != cv[0] or len(cu) != len(cv):
        return False
    if cu[0] == "n":
        return _same_values(np.asarray(cu[2], dtype=np.float64), np.asarray(cv[2], dtype=np.float64))
    if isinstance(cu[4], tuple) or isinstance(cv[4], tuple):  # index maps (xtx#1qr7)
        if not (isinstance(cu[4], tuple) and isinstance(cv[4], tuple) and cu[4][1] == cv[4][1]
                and _same_values(np.asarray(cu[4][0]), np.asarray(cv[4][0]))):
            return False
    elif not _same_values(np.asarray(cu[4], dtype=np.float64), np.asarray(cv[4], dtype=np.float64)):
        return False
    return cu[3] == cv[3] and _same_values(np.asarray(cu[2]), np.asarray(cv[2]))


def _same_terms(parts) -> tuple:
    """(same, bound) for a combination (see DesignCombination._same_terms): the positions of the terms
    whose joint entries are all exactly +0, and a bound on the magnitude of every joint entry (inf when
    one may not be finite)."""
    (d1, s1), (d2, s2) = parts
    none = (frozenset(), np.inf)
    if d1._structure is None or d2._structure is None:
        return none
    one = np.ones(d1.n)
    a = one if s1 is None else s1
    b = one if s2 is None else s2
    if not (_core.all_finite(a) and np.array_equal(b, -a)):
        return none
    smax = max(1.0, float(np.abs(a).max())) if a.size else 1.0
    t1, t2 = _terms(d1), _terms(d2)
    if len(t1) != len(t2):
        return none
    same, bound = [], 1.0
    for k, (u, v) in enumerate(zip(t1, t2)):
        bu = smax * float(np.prod([_comp_bound(c) for c in u[2]]))
        if (u[0] == v[0] and u[1] == v[1] and len(u[2]) == len(v[2])
                and all(_same_comp(cu, cv) for cu, cv in zip(u[2], v[2]))):
            bv = bu
            if bu < _SAFE:
                same.append(k)
        else:
            bv = smax * float(np.prod([_comp_bound(c) for c in v[2]]))
        bound = max(bound, bu + bv)
    return frozenset(same), bound


def _check_pair(a: Design, b: Design) -> None:
    """Can rows of `a` and `b` be added? Same dimensions, columns and model spec, and the same rows."""
    if a is b:
        return
    if a.p != b.p or a.columns != b.columns:
        raise ValueError("The designs must have the same columns (the same names, in the same order).")
    if (a.model_spec is None) != (b.model_spec is None) or not _same_spec(a.model_spec, b.model_spec):
        raise ValueError("The designs must come from the same model spec (build one with `D.with_data()` of "
                         "the other): the same formula, levels, contrasts and transform state.")
    _check_rows(a, b)


def _check_rows(a: Design | None, b: Design | None) -> None:
    """Are the rows of `a` and `b` the same? The same number and, when both designs know them, the same positions in
    their data and equal row indexes (None: a matrix, nothing to check)."""
    if a is None or b is None or a is b:
        return
    if a.n != b.n:
        raise ValueError(f"The designs must have the same rows: they have {a.n} and {b.n}.")
    pa, pb = _positions(a), _positions(b)
    checked = pa is not None and pb is not None
    if checked and not np.array_equal(pa, pb):
        raise ValueError("The designs have the same number of rows but not the same rows of their data "
                         "(missing values dropped different rows, or rows were selected differently): "
                         "row i of one would be combined with another observation of the other.")
    ia, ib = a.index, b.index
    if ia is not None and ib is not None:
        if not ia.equals(ib):
            raise ValueError("The designs have the same number of rows but different row indexes: "
                             "row i of one would be combined with another observation of the other.")
        if not checked and not ia.is_unique:
            raise ValueError("The row index has duplicate labels, so the rows of the two designs cannot be "
                             "matched: give the data a unique index.")


def _combine(parts: list) -> Any:
    if len(parts) == 1:
        d, s = parts[0]
        return d if s is None else d._scaled(s)
    if len(parts) > 2:
        raise ValueError("A combination has at most two designs (as in R): `D1 - D0`, `s1 * D1 - s0 * D0`.")
    return DesignCombination(parts)


def _negate(parts: list) -> list:
    return [(d, -np.ones(d.n) if s is None else -s) for d, s in parts]


def _scale_vector(s: Any, n: int) -> np.ndarray:
    if isinstance(s, (Design, _Algebra)):
        raise ValueError("`*` and `/` between two designs are not supported.")
    a = np.asarray(s.to_numpy() if hasattr(s, "to_numpy") else s)
    if a.dtype.kind not in "biuf" or a.ndim > 1 or a.size not in (1, n):
        raise ValueError(f"A design can only be scaled by a number or a numeric vector of length {n} "
                         "(one value per row).")
    a = a.astype(np.float64).reshape(-1)
    return np.full(n, a[0]) if a.size == 1 else a


def add(x: Any, y: Any, sign: int = 1) -> Any:
    """x + y (or x - y): designs, scaled designs, combinations, or column subsets alike."""
    if isinstance(x, DesignColumns) or isinstance(y, DesignColumns):
        if not (isinstance(x, DesignColumns) and isinstance(y, DesignColumns)) or not np.array_equal(
                x._cols, y._cols) or x._parent.columns != y._parent.columns:
            op = "+" if sign > 0 else "-"
            raise ValueError(f"`{op}` of column subsets needs two designs with the same columns, subset alike: "
                             f"take the columns of the result, `(D1 {op} D0)[:, j]`.")
        return DesignColumns(add(x._parent, y._parent, sign), x._cols)
    py = _parts(y)
    return _combine(_parts(x) + (py if sign > 0 else _negate(py)))


# ----------------------------------------------------------------------
# Column indices
# ----------------------------------------------------------------------


def _is_array_index(k: Any) -> bool:
    if isinstance(k, (list, tuple)) or hasattr(k, "to_numpy"):
        return True
    return isinstance(k, np.ndarray) and k.ndim > 0


def _column_positions(j: Any, columns: list) -> np.ndarray:
    """The positions (intp) of the columns `j`: an integer, a name, a slice, integers, names or a mask."""
    p = len(columns)
    if isinstance(j, slice):
        if any(isinstance(v, str) for v in (j.start, j.stop)):
            raise IndexError("Slice columns by position; select names with a list.")
        return np.arange(*j.indices(p), dtype=np.intp)
    scalar = not _is_array_index(j)
    if hasattr(j, "to_numpy"):
        j = j.to_numpy()
    a = np.asarray(j if not isinstance(j, tuple) else list(j))
    if a.size == 0 and not scalar:
        return np.zeros(0, dtype=np.intp)
    if a.dtype.kind == "b":
        if scalar or a.shape != (p,):
            raise IndexError(f"A boolean column index must have one value per column ({p}).")
        return np.flatnonzero(a).astype(np.intp)
    if a.dtype.kind in "iu" and a.ndim <= 1:
        if np.any(a >= p) or (a.dtype.kind == "i" and np.any(a < -p)):
            raise IndexError("Column index out of bounds.")
        out = np.atleast_1d(a).astype(np.intp)
        out[out < 0] += p
        return out
    if a.ndim <= 1 and (a.dtype.kind == "U" or (a.dtype.kind == "O" and all(isinstance(v, str) for v in a.ravel()))):
        where: dict[str, list[int]] = {}
        for k, nm in enumerate(columns):
            where.setdefault(nm, []).append(k)
        out = []
        for nm in np.atleast_1d(a).tolist():
            pos = where.get(nm)
            if pos is None:
                raise KeyError(f"No column named {nm!r}.")
            if len(pos) > 1:
                raise ValueError(f"Several columns are named {nm!r}: select them by position.")
            out.append(pos[0])
        return np.asarray(out, dtype=np.intp)
    raise IndexError("Select columns with an integer, a name, a slice, a list of integers or names, "
                     "or a boolean mask.")


def _select(x: Any, i: Any, j: Any) -> Any:
    """x[i, j] for a design, a combination or a column subset (columns j of rows i)."""
    if _is_array_index(i) and _is_array_index(j):
        raise IndexError("`D[i, j]` with two arrays is not supported (neither numpy's paired selection nor a "
                         "Cartesian one): select the rows, then the columns, `D[i][:, j]`.")
    if not (i is Ellipsis or (isinstance(i, slice) and i == slice(None))):
        x = x[i]
    return x._columns(_column_positions(j, x.columns))


def _subset(parent: Any, cols: np.ndarray) -> Any:
    cols = np.ascontiguousarray(cols, dtype=np.intp)
    if np.array_equal(cols, np.arange(parent.p)):
        return parent
    return DesignColumns(parent, cols)


# ----------------------------------------------------------------------
# The transposed products
# ----------------------------------------------------------------------


class TransposedAlgebra:
    """X' of a combination or a column subset: ``J.T @ Y``."""

    __array_priority__ = 100
    __array_ufunc__ = None

    def __init__(self, x: Any):
        self.design = x

    @property
    def shape(self) -> tuple[int, int]:
        return (self.design.p, self.design.n)

    @property
    def T(self) -> Any:
        return self.design

    def __matmul__(self, Y: Any) -> np.ndarray:
        if Y is self.design:
            return self.design.crossprod()
        return self.design._tmatmul(Y)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return self.design.__array__(dtype=dtype, copy=copy).T


# ----------------------------------------------------------------------
# What combinations and subsets share
# ----------------------------------------------------------------------


class _Algebra:
    __array_priority__ = 100
    __array_ufunc__ = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.p)

    def __len__(self) -> int:
        return self.n

    @property
    def T(self) -> TransposedAlgebra:
        """The transposed matrix: ``x.T @ Y`` is X'Y without forming X."""
        return TransposedAlgebra(self)

    def __rmatmul__(self, A: Any) -> np.ndarray:
        a = np.asarray(A, dtype=np.float64)
        if a.ndim == 1:
            return self.T @ a
        return (self.T @ a.T).T

    def _coef(self, B: Any) -> tuple[np.ndarray, bool]:
        b = np.asarray(B, dtype=np.float64)
        vec = b.ndim == 1
        if vec:
            b = b.reshape(-1, 1)
        if b.ndim != 2 or b.shape[0] != self.p:
            raise ValueError(f"matmul: the design has {self.p} columns, the operand {b.shape[0]} rows.")
        return np.asfortranarray(b), vec

    def sum(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column sums (axis=0, weighted by `weights`) or row sums (axis=1)."""
        if _reduction_axis(axis, weights) == 1:
            return self @ np.ones(self.p)
        w = _as_weights(weights, self.n)
        return self.T @ (np.ones(self.n) if w is None else w)

    def mean(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column means (axis=0, weighted by `weights`) or row means (axis=1)."""
        if _reduction_axis(axis, weights) == 1:
            return self.sum(axis=1) / self.p
        if weights is None:
            return self.sum() / self.n
        w = _as_weights(weights, self.n)
        return self.sum(weights=w) / w.sum()

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if copy is False:
            raise ValueError("Cannot convert this design without a copy")
        X = self.to_numpy()
        return X if dtype is None else X.astype(dtype, copy=False)

    def __getitem__(self, key: Any) -> Any:
        """Rows ``x[i]``, columns ``x[:, j]``, or both ``x[i, j]``, as for a :class:`Design`."""
        if isinstance(key, tuple):
            if len(key) != 2:
                raise TypeError("A design has two dimensions: select with `x[i]`, `x[:, j]` or `x[i, j]`.")
            i, j = key
            if not (isinstance(j, slice) and j == slice(None)):
                return _select(self, i, j)
            key = i
        if key is Ellipsis:
            key = slice(None)
        return self._rows(_row_positions(key, self.n))

    def _columns(self, cols: np.ndarray) -> Any:
        return _subset(self, cols)

    def __add__(self, other: Any) -> Any:
        return add(self, other, 1)

    def __radd__(self, other: Any) -> Any:
        return add(other, self, 1)

    def __sub__(self, other: Any) -> Any:
        return add(self, other, -1)

    def __rsub__(self, other: Any) -> Any:
        return add(other, self, -1)

    def __mul__(self, s: Any) -> Any:
        """``x * s`` (and ``s * x``): scale row i by ``s[i]``, a number or one value per row."""
        return self._scaled(s)

    __rmul__ = __mul__

    def __truediv__(self, s: Any) -> Any:
        """``x / s``: scale row i by ``1 / s[i]``."""
        if isinstance(s, (Design, _Algebra)):
            raise ValueError("`*` and `/` between two designs are not supported.")
        a = np.asarray(s.to_numpy() if hasattr(s, "to_numpy") else s, dtype=np.float64)
        return self._scaled(1.0 / a)

    def __neg__(self) -> Any:
        return self._scaled(-1.0)

    def __pos__(self) -> Any:
        return self


# ----------------------------------------------------------------------
# Combinations
# ----------------------------------------------------------------------


class DesignCombination(_Algebra):
    """A combination of two designs: row i is ``s1[i] x1_i + s2[i] x2_i``.

    Made by ``D1 + D0``, ``D1 - D0`` or ``s1 * D1 - s0 * D0`` (``s`` a number
    or one value per row), typically ``D1 = D.with_data(nd1)`` and
    ``D0 = D.with_data(nd0)``, the designs of two counterfactual data sets:
    ``J @ beta`` is then the comparison and
    ``np.sqrt(XtX.quadratic_diagonal(J, V))`` its standard error, without
    forming either matrix (R: ``D1 - D0``, ``s1 * D1 - s0 * D0``).

    The products are those of the dense matrix
    ``s1[:, None] * X1 + s2[:, None] * X2``, up to rounding, with its NaN
    and Inf: the two rows are added, entry by entry, before any product
    (the joint-row kernels of the C core, shared with R), so that identical
    entries cancel exactly and the quadratic form of a difference has its
    two cross terms, ``diag((A - B) V (A - B)')``, not
    ``diag(A V A') - diag(B V B')``. Nothing of size n x p is formed, except
    by ``np.asarray(J)``.

    The two designs must have the same columns (names and order), the same
    model spec (formula, levels, contrasts and transform state: one design
    and ``with_data()`` of it) and the same rows: ``n``, and, when both know
    them, the same positions of their rows in their data (missing values can
    drop different rows of two data sets of the same length) and equal row
    indexes; an index with duplicate labels is only accepted when the
    positions were checked. Designs from numpy matrices are checked on
    ``n`` and their column names only. A combination has at most two
    designs, as in R.

    A scale of a whole combination, ``s * (D1 - D0)`` (or ``-J``, ``J / k``),
    multiplies its rows after they are formed, so that the difference stays
    that of the operands. When a scale, or an entry of the designs, is
    outside about ``1e-100`` to ``1e100`` (or not finite), applying the
    scale afterwards could overflow where the scaled entries do not: the
    scale then goes into the operands (``s * D1 - s * D0``), for the matrix,
    its products and :func:`design_finite` alike. Operands scaled separately,
    ``s1 * D1 - s0 * D0``, are scaled before their rows are added.

    Supported: ``J @ B``, ``A @ J``, ``J.T @ Y``, ``J.crossprod(weights=)``,
    ``J.sum()``, ``J.mean()``, ``np.asarray(J)``, rows ``J[i]``, columns
    ``J[:, j]`` (a :class:`DesignColumns`), ``s * J``, ``-J``,
    :func:`quadratic_diagonal`, :func:`design_statistic` and
    :func:`design_finite`. Remote designs cannot be combined.

    Attributes
    ----------
    n, p : int
        The number of rows and columns.
    columns : list of str
        The column names, those of the designs.
    index, model_spec
        Those of the first design.

    Examples
    --------
    >>> import pandas as pd, numpy as np, XtX
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
    >>> D = XtX.design_matrix("~ x * f", d)
    >>> J = D.with_data(d.assign(x=d.x + 1)) - D.with_data(d)
    >>> J
    <XtX.DesignCombination: 4 x 4 (D1 - D2): Intercept, x, f[T.b], x:f[T.b]>
    >>> np.asarray(J)
    array([[0., 1., 0., 0.],
           [0., 1., 0., 1.],
           [0., 1., 0., 0.],
           [0., 1., 0., 1.]])
    >>> J @ np.array([1.0, 2.0, 3.0, 4.0])
    array([2., 6., 2., 6.])
    >>> XtX.quadratic_diagonal(J, np.eye(4))
    array([1., 2., 1., 2.])
    """

    def __init__(self, parts: list, outer: np.ndarray | None = None, *, _checked: bool = False):
        out = []
        for d, sc in parts:
            if not isinstance(d, Design):
                raise TypeError("A combination is made of two designs: `D1 - D0`, `s1 * D1 - s0 * D0`.")
            from ._remote import RemoteDesign

            if isinstance(d, RemoteDesign):
                raise TypeError("Arithmetic between designs needs designs in memory, not remote ones.")
            if d._scale is not None:  # (a scaled design: its scale joins the operand's)
                sc = d._scale if sc is None else d._scale * np.asarray(sc, dtype=np.float64)
                d = d._unscaled()
            if sc is not None:
                sc = np.ascontiguousarray(np.broadcast_to(np.asarray(sc, dtype=np.float64), (d.n,)))
            out.append((d, sc))
        if len(out) != 2:
            raise ValueError("A combination has two designs.")
        (d1, s1), (d2, s2) = out
        if not _checked:
            _check_pair(d1, d2)
        # (the kernels give both designs the first one's dimensions: always checked)
        if d1.n != d2.n or d1.p != d2.p:
            raise ValueError("The designs must have the same rows and columns.")
        if outer is not None:
            outer = np.broadcast_to(np.asarray(outer, dtype=np.float64), (d1.n,))
        self._parts = ((d1, s1), (d2, s2))
        # a scale of the whole combination (s * (D1 - D0)), applied to the joint row after it is formed, so
        # that the difference is that of the operands; None for 1
        self._outer = None if outer is None else np.ascontiguousarray(outer, dtype=np.float64)
        self.n, self.p = d1.n, d1.p
        self.columns = list(d1.columns)
        self.index = d1.index
        self.model_spec = d1.model_spec
        self._cache: dict[str, Any] = {}

    def __repr__(self) -> str:
        def const(s, v):
            return s is None and v == 1 or s is not None and bool((s == v).all())

        (_, s1), (_, s2) = self._parts
        if const(s1, 1) and const(s2, -1):
            expr = "D1 - D2"
        elif const(s1, 1) and const(s2, 1):
            expr = "D1 + D2"
        else:
            expr = "s1 * D1 + s2 * D2"
        if self._outer is not None:
            expr = f"s * ({expr})"
        cols = ", ".join(self.columns[:6]) + (", ..." if self.p > 6 else "")
        return f"<XtX.DesignCombination: {self.n} x {self.p} ({expr}): {cols}>"

    def _distributed(self) -> "DesignCombination":
        """The same rows with the outer scale moved into the operands' scales (s s1 x1 + s s2 x2): for scales
        outside the range where applying them after the joint row is safe (the dense semantics of their
        non-finite values and no overflow of the unscaled products), at the cost of the exactness of the
        difference."""
        o = self._outer
        if o is None:
            return self
        return DesignCombination([(d, o if sc is None else sc * o) for d, sc in self._parts], _checked=True)

    def _fold(self, operand: Any = None, weights: Any = None) -> bool:
        """Can the outer scale be applied to a product of the joint rows? (The rule of a scaled Design.)"""
        return (_bounded(self) and (weights is None or _core.safe_scale(weights))
                and (operand is None or _core.in_range(operand, 1e-100, 1e100)))

    def _call(self, op: int, A: Any = None, grp: Any = None, G: int = 1) -> np.ndarray:
        (d1, s1), (d2, s2) = self._parts
        t1, t2 = _terms(d1), _terms(d2)
        same = self._skip(op, A)
        if same:
            t1 = [t for k, t in enumerate(t1) if k not in same]
            t2 = [t for k, t in enumerate(t2) if k not in same]
        return _core.rows(op, self.n, self.p, t1, A, grp, G, threads(), s1, t2, s2)

    def _skip(self, op: int, A: Any) -> frozenset:
        """The terms that operation `op` with operand `A` can leave out: those whose joint entries are all
        exactly +0 (the same values in both designs, finite and without missing codes, scales that cancel,
        s2 = -s1, finite, and products that cannot overflow: s1 x + s2 x = s1 x - s1 x = +0). A product
        with an entry +0 is a signed zero, which leaves a sum unchanged, when the other operand is finite:
        the operand (coefficients, weights, V), and, for the products of two entries of a row (Gram matrix,
        quadratic diagonal), the other entries, which must then all be finite (and, for the quadratic
        diagonal, small enough that the row times V cannot overflow, where the kernel would list every
        column)."""
        info = self._cache.get("same_terms")
        if info is None:
            info = _same_terms(self._parts)
            if not _shared_storage(self):
                self._cache["same_terms"] = info
        same, bound = info
        if not same or (A is not None and not _core.all_finite(np.ravel(A, order="K"))):
            return frozenset()
        if op == _GRAM and not bound < _SAFE:
            return frozenset()
        if op == _QUAD and not self.p * bound * float(np.abs(A).max()) < _SAFE:
            return frozenset()
        return same

    def __matmul__(self, B: Any) -> np.ndarray:
        """J B: B a vector of p coefficients (gives n values) or a p x K matrix."""
        b, vec = self._coef(B)
        if self.p == 0:
            out = np.zeros((self.n, b.shape[1]))
        elif self._outer is None:
            out = self._call(_MULT, b)
        elif self._fold(b):
            out = self._outer[:, None] * self._call(_MULT, b)
        else:
            out = self._distributed()._call(_MULT, b)
        return out[:, 0] if vec else out

    def _tmatmul(self, Y: Any) -> np.ndarray:
        if isinstance(Y, (Design, _Algebra)):
            Y = np.asarray(Y)
        y, vec = _as_float_matrix(Y, self.n, "Y")
        if self._outer is None:
            out = self._call(_CROSSPROD, y)
        elif self._fold(y):
            out = self._call(_CROSSPROD, np.asfortranarray(self._outer[:, None] * y))
        else:
            out = self._distributed()._call(_CROSSPROD, y)
        return out[:, 0] if vec else out

    def crossprod(self, *, weights: Any = None) -> np.ndarray:
        """J'J, or J' diag(weights) J with ``weights`` (one per row): p x p,
        the cross products of the two designs included."""
        w = _as_weights(weights, self.n)
        if self._outer is None:
            return self._call(_GRAM, w)
        if self._fold(weights=w):
            return self._call(_GRAM, self._outer**2 * (1.0 if w is None else w))
        return self._distributed()._call(_GRAM, w)

    def to_numpy(self) -> np.ndarray:
        """The dense matrix (n x p, float64): ``s1[:, None] * X1 + s2[:, None] * X2``
        (times ``s[:, None]`` for ``s * (D1 - D0)``)."""
        if self.p == 0 or self.n == 0:
            return np.zeros((self.n, self.p))
        if self._outer is None:
            return self._call(_DENSE)
        if not _bounded(self):
            return self._distributed()._call(_DENSE)
        out = self._call(_DENSE)
        out *= self._outer[:, None]
        return out

    def _quad(self, V: np.ndarray) -> np.ndarray:
        if self.p == 0:
            return np.zeros(self.n)
        V = np.asfortranarray(V)
        if self._outer is None:
            return self._call(_QUAD, V)
        if self._fold(V):
            return self._outer**2 * self._call(_QUAD, V)
        return self._distributed()._call(_QUAD, V)

    def _finite(self) -> np.ndarray:
        """For each row of ``np.asarray(J)``, are all its entries finite?"""
        if self._outer is None:
            return self._call(_FINITE).astype(bool)
        if _bounded(self):  # (finite entries and scales whose products cannot overflow)
            return self._call(_FINITE).astype(bool) & np.isfinite(self._outer)
        return self._distributed()._call(_FINITE).astype(bool)

    def _group_sums(self, codes: np.ndarray, G: int, wv: np.ndarray | None) -> np.ndarray:
        x = self
        if self._outer is not None:
            if self._fold(weights=wv):
                wv = self._outer * (1.0 if wv is None else wv)
            else:
                x = self._distributed()
        W = np.ones((self.n, 1)) if wv is None else wv.reshape(-1, 1)
        return x._call(_CROSSPROD, np.asfortranarray(W), np.ascontiguousarray(codes, dtype=np.int32), G).T

    def _rows(self, rows: np.ndarray) -> "DesignCombination":
        return DesignCombination([(d._rows(rows), None if s is None else s[rows]) for d, s in self._parts],
                                 None if self._outer is None else self._outer[rows], _checked=True)

    def _scaled(self, s: Any) -> "DesignCombination":
        a = _scale_vector(s, self.n)
        return DesignCombination(list(self._parts), a if self._outer is None else self._outer * a, _checked=True)


# ----------------------------------------------------------------------
# Column subsets
# ----------------------------------------------------------------------


def _rows_finite(x: Any) -> np.ndarray:
    """For each row of a design or a combination, are all its entries finite?"""
    if isinstance(x, DesignCombination):
        return x._finite()
    if x.n == 0 or x.p == 0:
        return np.ones(x.n, dtype=bool)
    if x.structured and (x._scale is None or _core.safe_scale(x._scale)):
        return np.ones(x.n, dtype=bool)
    d = x._unscaled()
    return _core.rows(_FINITE, x.n, x.p, _terms(d), None, None, 1, threads(), x._scale).astype(bool)


class DesignColumns(_Algebra):
    """Columns of a design, without forming it: ``D[:, j]``.

    The parent (a :class:`Design` or a :class:`DesignCombination`) and the
    positions of the selected columns, in the requested order, repeats
    allowed. The products are those of ``np.asarray(D)[:, j]``, computed
    from the parent: results column by column (``x.T @ Y``,
    ``x.crossprod()``, column sums and means, :func:`design_statistic`) are
    the parent's at the selected columns; products that mix the columns of
    a row (``x @ B``, :func:`quadratic_diagonal`, row sums) are the parent's
    with coefficients that are zero for the other columns (and summed over
    a repeated column), the rows where a column left out is not finite
    (where 0 * Inf would give NaN) computed from their dense rows, a block
    at a time; for :func:`quadratic_diagonal`, every row that is not finite
    in the parent (V padded with zeros meets an Inf of a selected column too). With a repeated column and coefficients or entries that are
    not finite or beyond about ``1e100``, where summing coefficients could
    overflow or lose a NaN, every row is computed from its dense row. Rows
    (``x[i]``), columns of columns (``x[:, k]``), scales (``s * x``) and
    ``x1 - x0`` of two subsets with the same columns
    (``(D1 - D0)[:, j]``) are subsets again. A selection of all the columns
    in order is the parent itself. Built by ``D[:, j]`` (see
    :meth:`Design.__getitem__`); R: ``D[, j]``.

    Examples
    --------
    >>> import pandas as pd, numpy as np, XtX
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
    >>> D = XtX.design_matrix("~ x * f", d)
    >>> J = D.with_data(d.assign(x=d.x + 1)) - D.with_data(d)
    >>> keep = ["x", "x:f[T.b]"]
    >>> J[:, keep] @ np.array([3.0, 4.0])
    array([3., 7., 3., 7.])
    >>> D[:, ["x", "x"]].crossprod()
    array([[30., 30.],
           [30., 30.]])
    """

    def __init__(self, parent: Any, cols: np.ndarray):
        self._parent = parent
        self._cols = np.ascontiguousarray(cols, dtype=np.intp)
        self.n, self.p = parent.n, len(self._cols)
        self.columns = [parent.columns[c] for c in self._cols]
        self.index = parent.index
        self.model_spec = parent.model_spec
        self._bad_rows: list = [None, None]  # (products, quadratic diagonal)

    def __repr__(self) -> str:
        cols = ", ".join(self.columns[:6]) + (", ..." if self.p > 6 else "")
        kind = type(self._parent).__name__
        return f"<XtX.DesignColumns: {self.n} x {self.p} (of the {self._parent.p} columns of a {kind}): {cols}>"

    def _blocks(self, rows: np.ndarray):
        """The dense rows `rows` of the parent, a block of about 2 MiB at a time: (positions, matrix)."""
        step = max(1, (_BLOCK // 4) // max(1, self._parent.p))
        for k in range(0, len(rows), step):
            r = rows[k:k + step]
            yield r, np.asarray(self._parent[r])

    def _bad(self, quad: bool = False) -> np.ndarray:
        """The rows where a column of the parent that is not selected is not finite (their products are
        computed from their dense rows); for the quadratic diagonal (``quad``), every row of the parent that
        is not finite, as the zeros padding V meet its non-finite entries in either kind of column. Found
        once, unless the parent reads storage the caller can change."""
        if self._bad_rows[quad] is not None:
            return self._bad_rows[quad]
        P = self._parent
        other = np.setdiff1d(np.arange(P.p), self._cols)
        rows = [np.zeros(0, dtype=np.intp)]
        if other.size and self.n:
            cand = np.flatnonzero(~_rows_finite(P))
            if quad:
                rows.append(cand)
            else:
                for r, Xc in self._blocks(cand):
                    rows.append(r[~np.isfinite(Xc)[:, other].all(axis=1)])
        out = np.concatenate(rows)
        if not _shared_storage(P):
            self._bad_rows[quad] = out
        return out

    def _dense_only(self, operand: np.ndarray, quad: bool = False) -> bool:
        """Must every row be computed from its dense row? With a repeated column, the parent's product sums
        its coefficients first: only when that cannot overflow or change a NaN. Within :func:`_bounded`, the
        scaled entries are within 1e+-150 (1e+-200 with the outer scale of a combination) and x b within
        1e+-300; the quadratic diagonal (``quad``) squares them, so it also needs s^2 |V| within
        [1e-100, 1e100], for x s V s x within 1e+-300."""
        if len(np.unique(self._cols)) == self.p:
            return False
        if not (_core.in_range(operand, 1e-100, 1e100) and _bounded(self._parent)):
            return True
        a = np.abs(operand[operand != 0])
        if not quad or a.size == 0:
            return False
        lo, hi = _scale_range(self._parent)
        return not (hi * hi * a.max() <= 1e100 and lo * lo * a.min() >= 1e-100)

    def _pad(self, b: np.ndarray) -> np.ndarray:
        out = np.zeros((self._parent.p, b.shape[1]))
        np.add.at(out, self._cols, b)
        return out

    def __matmul__(self, B: Any) -> np.ndarray:
        """X[:, j] B: B a vector of p coefficients (one per selected column) or a p x K matrix."""
        b, vec = self._coef(B)
        if self._dense_only(b):
            out, rows = np.empty((self.n, b.shape[1])), np.arange(self.n)
        else:
            out, rows = np.array(self._parent @ self._pad(b), dtype=np.float64), self._bad()
        for r, Xc in self._blocks(rows):
            out[r] = Xc[:, self._cols] @ b
        return out[:, 0] if vec else out

    def _tmatmul(self, Y: Any) -> np.ndarray:
        if isinstance(Y, (Design, _Algebra)):
            Y = np.asarray(Y)
        y, vec = _as_float_matrix(Y, self.n, "Y")
        out = (self._parent.T @ y)[self._cols]
        return out[:, 0] if vec else out

    def crossprod(self, *, weights: Any = None) -> np.ndarray:
        """X[:, j]' X[:, j], or with ``weights`` X[:, j]' diag(weights) X[:, j]: those of the parent at the
        selected columns."""
        G = self._parent.crossprod(weights=weights)
        return G[np.ix_(self._cols, self._cols)]

    def to_numpy(self) -> np.ndarray:
        """The dense matrix (n x p, float64), formed a block of the parent's rows at a time."""
        out = np.empty((self.n, self.p))
        if self.p == 0:
            return out
        step = max(1, _BLOCK // max(1, self._parent.p))
        for i0 in range(0, self.n, step):
            i1 = min(self.n, i0 + step)
            out[i0:i1] = np.asarray(self._parent[i0:i1])[:, self._cols]
        return out

    def _quad(self, V: np.ndarray) -> np.ndarray:
        from ._design import quadratic_diagonal

        cols, P = self._cols, self._parent.p
        if self._dense_only(V, quad=True):
            out, rows = np.empty(self.n), np.arange(self.n)
        else:
            Vp = np.zeros((P, P))
            np.add.at(Vp, (cols[:, None], cols[None, :]), V)
            out, rows = np.array(quadratic_diagonal(self._parent, Vp), dtype=np.float64), self._bad(True)
        for r, Xc in self._blocks(rows):
            X = Xc[:, cols]
            out[r] = np.sum((X @ V) * X, axis=1)
        return out

    def _finite(self) -> np.ndarray:
        fin = _rows_finite(self._parent)
        for r, Xc in self._blocks(np.flatnonzero(~fin)):
            fin[r] = np.isfinite(Xc[:, self._cols]).all(axis=1)
        return fin

    def _group_sums(self, codes: np.ndarray, G: int, wv: np.ndarray | None) -> np.ndarray:
        from ._design import _group_sums

        return _group_sums(self._parent, codes, G, wv)[:, self._cols]

    def _rows(self, rows: np.ndarray) -> "DesignColumns":
        return DesignColumns(self._parent[rows], self._cols)

    def _columns(self, cols: np.ndarray) -> Any:
        return _subset(self._parent, self._cols[cols])

    def _scaled(self, s: Any) -> "DesignColumns":
        return DesignColumns(self._parent * s, self._cols)
