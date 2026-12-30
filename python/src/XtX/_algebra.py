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
of a row (``@``, row sums) take coefficients
padded with zeros, and the rows where a column left out is not finite (0 *
Inf is NaN) are computed from their dense rows, found once and kept.
Quadratic forms use the selected entries directly.
"""

from __future__ import annotations

from ._graph import record

from typing import Any

import numpy as np

from . import _core
from ._design import Design, _as_float_matrix, _as_weights, _reduction_axis, _row_positions
from ._numpy import MatrixProtocol, TransposedMatrix, as_row_scale, unwrap
from ._options import n_threads

_MULT, _CROSSPROD, _GRAM, _QUAD, _FINITE, _RESPONSE, _DENSE = range(7)
# The default largest result of the Gram matrices per group (values).
_MAX_SIZE = float(_core.GROUP_MAX)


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
        return x._fold()
    if isinstance(x, DesignColumns):
        return _bounded(x._parent)
    if x._scale is not None and not _core.safe_scale(x._scale):
        return False
    if x._structure is not None:
        return x.structured
    ok = x._cache.get("bounded")
    if ok is None:
        ok = _core.safe_product(x._dense)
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
        raise ValueError("The designs must come from the same model spec (build one with "
                         "`D.model_spec.get_model_matrix(data)` "
                         "from the other): the same formula, levels, contrasts and transform state.")
    _check_rows(a, b)


def _check_rows(a: Design | None, b: Design | None) -> None:
    """Are the rows of `a` and `b` the same? The same number and, when both designs know them, the same positions in
    their data and equal row indexes (None: a matrix, nothing to check)."""
    if a is None or b is None or a is b:
        return
    if a.n != b.n:
        raise ValueError(f"The designs must have the same rows: they have {a.n} and {b.n}.")
    checked = a._src is not None and b._src is not None
    # the positions of the rows in the data (None: all of them, in order)
    pa, pb = (d._src[1] if checked else None for d in (a, b))
    if pa is not pb and not np.array_equal(*(np.arange(a.n) if k is None else k for k in (pa, pb))):
        raise ValueError("The designs have the same number of rows but not the same rows of their data "
                         "(missing values dropped different rows, or rows were selected differently): "
                         "row i of one would be combined with another observation of the other.")
    ia, ib = a.index, b.index
    if ia is not None and ib is not None:
        if not (ia.equals(ib) if hasattr(ia, "equals") and type(ia) is type(ib) else np.array_equal(ia, ib)):
            raise ValueError("The designs have the same number of rows but different row indexes: "
                             "row i of one would be combined with another observation of the other.")
        if not checked and not getattr(ia, "is_unique", True):  # (an array holds positions, which identify rows)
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
    a = as_row_scale(s, n)
    if a.dtype.kind not in "biuf" or a.ndim > 1 or a.size not in (1, n):
        raise ValueError(f"A design can only be scaled by a number or a numeric vector of length {n} "
                         "(one value per row).")
    a = a.astype(np.float64).reshape(-1)
    return np.full(n, a[0]) if a.size == 1 else a


def add(x: Any, y: Any, sign: int = 1) -> Any:
    """x + y (or x - y): designs, scaled designs, combinations, or column subsets alike."""
    if isinstance(x, np.ndarray) != isinstance(y, np.ndarray):  # (columns, as `D - g @ m`: numpy's arithmetic)
        A, B = np.asarray(x), np.asarray(y)
        n = (y if isinstance(x, np.ndarray) else x).n
        other = A if isinstance(x, np.ndarray) else B
        if other.ndim != 2:
            raise TypeError("`+` and `-` need two designs, or a design and a matrix with one row per row of it.")
        if other.shape[0] != n:
            raise ValueError(f"`+` and `-` of a design and an array need a matrix with {n} rows.")
        return A + B if sign > 0 else A - B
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


class TransposedAlgebra(TransposedMatrix):
    """X' of a combination or a column subset: ``J.T @ Y``."""

    __array_priority__ = 100
    __array_ufunc__ = None

    def __init__(self, x: Any):
        self.design = x

    @record
    def __matmul__(self, Y: Any) -> np.ndarray:
        Y = unwrap(Y)
        if Y is self.design:
            return self.design.crossprod()
        if _in_memory(Y):  # (X'Y of two designs: without forming Y)
            return crossprod(self.design, Y)
        return self.design._tmatmul(Y)


# ----------------------------------------------------------------------
# What combinations and subsets share
# ----------------------------------------------------------------------


class _Algebra(MatrixProtocol):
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

    @record
    def sum(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column sums (axis=0, weighted by `weights`) or row sums (axis=1)."""
        if _reduction_axis(axis, weights) == 1:
            return self @ np.ones(self.p)
        w = _as_weights(weights, self.n)
        return self.T @ (np.ones(self.n) if w is None else w)

    @record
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

    @record
    def __add__(self, other: Any) -> Any:
        return add(self, other, 1)

    def __radd__(self, other: Any) -> Any:
        return add(other, self, 1)

    @record
    def __sub__(self, other: Any) -> Any:
        return add(self, other, -1)

    def __rsub__(self, other: Any) -> Any:
        return add(other, self, -1)

    @record
    def __mul__(self, s: Any) -> Any:
        """``x * s`` (and ``s * x``): scale row i by ``s[i]``, a number or one value per row."""
        return self._scaled(s)

    __rmul__ = __mul__

    @record
    def __truediv__(self, s: Any) -> Any:
        """``x / s``: scale row i by ``1 / s[i]``."""
        if isinstance(s, (Design, _Algebra)):
            raise ValueError("`*` and `/` between two designs are not supported.")
        return self._scaled(1.0 / as_row_scale(s, self.n).astype(np.float64))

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
    or one value per row), typically ``D1 = D.model_spec.get_model_matrix(nd1)`` and
    ``D0 = D.model_spec.get_model_matrix(nd0)``, the designs of two counterfactual data sets:
    ``J @ beta`` is then the comparison and the square root of the output
    ``XtX.quadratic_diagonal(J, V)`` its standard error, without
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
    and ``D.model_spec.get_model_matrix(data)``) and the same rows: ``n``, and, when both know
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
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
    >>> D = model_matrix("~ x * f", d, materializer=XtX.FormulaicMaterializer)
    >>> J = D.model_spec.get_model_matrix(d.assign(x=d.x + 1)) - D.model_spec.get_model_matrix(d)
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
        (left, s), (right, t) = self._parts
        return (_bounded(left) and _bounded(right)
                and _core.can_fold(s, t, self._outer, weights, operand))

    def _call(self, op: int, A: Any = None, grp: Any = None, G: int = 1) -> np.ndarray:
        (d1, s1), (d2, s2) = self._parts
        t1, t2 = _terms(d1), _terms(d2)
        same = self._skip(op, A)
        if same:
            t1 = [t for k, t in enumerate(t1) if k not in same]
            t2 = [t for k, t in enumerate(t2) if k not in same]
        return _core.rows(op, self.n, self.p, t1, A, grp, G, n_threads(), s1, t2, s2)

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

    @record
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

    @record
    def crossprod(self, other: Any = None, *, weights: Any = None, by: Any = None, groups: Any = None,
                  max_size: float = _MAX_SIZE) -> np.ndarray:
        """J'J, or J' diag(weights) J with ``weights`` (one per row): p x p,
        the cross products of the two designs included. With ``other`` (a
        design, combination or columns on the same rows) J' diag(weights) Y;
        with ``by``, one block per group: see :meth:`Design.crossprod`."""
        if other is not None or by is not None or groups is not None:
            return crossprod(self, other, weights=weights, by=by, groups=groups, max_size=max_size)
        w = _as_weights(weights, self.n)
        if self._outer is None:
            return self._call(_GRAM, w)
        if self._fold(weights=w):
            return self._call(_GRAM, _core.scale_product(self._outer, self._outer, w))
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
                wv = self._outer if wv is None else _core.scale_product(self._outer, wv)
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
    return _core.rows(_FINITE, x.n, x.p, _terms(d), None, None, 1, n_threads(), x._scale).astype(bool)


class DesignColumns(_Algebra):
    """Columns of a design, without forming it: ``D[:, j]``.

    The parent (a :class:`Design` or a :class:`DesignCombination`) and the
    positions of the selected columns, in the requested order, repeats
    allowed. The products are those of ``np.asarray(D)[:, j]``, computed
    from the parent: results column by column (``x.T @ Y``,
    ``x.crossprod()``, column sums and means, :func:`design_statistic`) are
    the parent's at the selected columns; products that mix the columns of
    a row (``x @ B``, row sums) are the parent's
    with coefficients that are zero for the other columns (and summed over
    a repeated column), the rows where a column left out is not finite
    (where 0 * Inf would give NaN) computed from their dense rows, a block
    at a time. Quadratic forms operate on the selected row entries directly.
    For matrix products with a repeated column and coefficients or entries that are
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
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
    >>> D = model_matrix("~ x * f", d, materializer=XtX.FormulaicMaterializer)
    >>> J = D.model_spec.get_model_matrix(d.assign(x=d.x + 1)) - D.model_spec.get_model_matrix(d)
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
        self._bad_rows: np.ndarray | None = None

    def __repr__(self) -> str:
        cols = ", ".join(self.columns[:6]) + (", ..." if self.p > 6 else "")
        kind = type(self._parent).__name__
        return f"<XtX.DesignColumns: {self.n} x {self.p} (of the {self._parent.p} columns of a {kind}): {cols}>"

    def _blocks(self, rows: np.ndarray, output_width: int = 0):
        """The dense rows `rows` of the parent, a block of about 2 MiB at a time: (positions, matrix)."""
        step = _core.block_rows(max(self.p, self._parent.p, output_width), True)
        for k in range(0, len(rows), step):
            r = rows[k:k + step]
            yield r, np.asarray(self._parent[r])

    def _bad(self) -> np.ndarray:
        """The rows where a column of the parent that is not selected is not finite (their products are
        computed from their dense rows). Found once, unless the parent reads storage the caller can change."""
        if self._bad_rows is not None:
            return self._bad_rows
        P = self._parent
        other = np.setdiff1d(np.arange(P.p), self._cols)
        rows = [np.zeros(0, dtype=np.intp)]
        if other.size and self.n:
            cand = np.flatnonzero(~_rows_finite(P))
            for r, Xc in self._blocks(cand):
                rows.append(r[~np.isfinite(Xc)[:, other].all(axis=1)])
        out = np.concatenate(rows)
        if not _shared_storage(P):
            self._bad_rows = out
        return out

    def _dense_only(self, operand: np.ndarray, quad: bool = False) -> bool:
        """Must every row be computed from its dense row? With a repeated column, the parent's product sums
        its coefficients first: only when that cannot overflow or change a NaN. Within :func:`_bounded`, the
        scaled entries are within 1e+-150 (1e+-200 with the outer scale of a combination) and x b within
        1e+-300; the quadratic diagonal (``quad``) squares them, so it also needs s^2 |V| within
        [1e-100, 1e100], for x s V s x within 1e+-300."""
        if len(np.unique(self._cols)) == self.p:
            return False
        if not _bounded(self._parent):
            return True
        if quad:
            return not _core.safe_product(operand, _scale_range(self._parent))
        return not _core.safe_product(operand)

    def _pad(self, b: np.ndarray) -> np.ndarray:
        return _core.collapse(self._parent.p, self._cols.astype(np.int32, copy=False), b, False)

    @record
    def __matmul__(self, B: Any) -> np.ndarray:
        """X[:, j] B: B a vector of p coefficients (one per selected column) or a p x K matrix."""
        b, vec = self._coef(B)
        if self._dense_only(b):
            out, rows = np.empty((self.n, b.shape[1])), np.arange(self.n)
        else:
            out, rows = np.array(self._parent @ self._pad(b), dtype=np.float64), self._bad()
        for r, Xc in self._blocks(rows, b.shape[1]):
            out[r] = Xc[:, self._cols] @ b
        return out[:, 0] if vec else out

    def _tmatmul(self, Y: Any) -> np.ndarray:
        if isinstance(Y, (Design, _Algebra)):
            Y = np.asarray(Y)
        y, vec = _as_float_matrix(Y, self.n, "Y")
        out = (self._parent.T @ y)[self._cols]
        return out[:, 0] if vec else out

    @record
    def crossprod(self, other: Any = None, *, weights: Any = None, by: Any = None, groups: Any = None,
                  max_size: float = _MAX_SIZE) -> np.ndarray:
        """X[:, j]' X[:, j], or with ``weights`` X[:, j]' diag(weights) X[:, j]; with ``other`` (columns of the
        same or another design on the same rows, or a design) the rectangular block X[:, j]' diag(weights) Y;
        with ``by``, one block per group (see :meth:`Design.crossprod`). Computed from the entries of the
        selected columns only when the parent is wide and the block small (or the parent's own product
        would not take the structured kernels), else from the parent's product at the selected columns."""
        return crossprod(self, other, weights=weights, by=by, groups=groups, max_size=max_size)

    def to_numpy(self) -> np.ndarray:
        """The dense matrix (n x p, float64), formed a block of the parent's rows at a time."""
        out = np.empty((self.n, self.p))
        if self.p == 0:
            return out
        step = _core.block_rows(max(self.p, self._parent.p))
        for i0 in range(0, self.n, step):
            i1 = min(self.n, i0 + step)
            out[i0:i1] = np.asarray(self._parent[i0:i1])[:, self._cols]
        return out

    def _quad(self, V: np.ndarray) -> np.ndarray:
        # Collapse safe repeats before evaluating the selected rows. Outside
        # those bounds, retain each occurrence so 0 * Inf is still observed.
        parent, cols = self._parent, self._cols
        if not self.p:
            return np.zeros(self.n)
        # Combining different columns changes the order of cancellation
        # even with moderate coefficients. Only reduce a single repeated column.
        if self.p > 1 and np.all(cols == cols[0]) and not self._dense_only(V, quad=True):
            V = _core.collapse(1, np.zeros(self.p, dtype=np.int32), V, True)
            cols = cols[:1]
        outer = None
        if isinstance(parent, DesignCombination) and parent._outer is not None:
            if _bounded(parent):
                outer = parent._outer
            else:
                parent = parent._distributed()
        spec, left = _quad_rows(parent, cols, V)
        return _core.quad_sel(self.n, spec, V if left.all() else V[np.ix_(left, left)], outer, n_threads())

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


# ----------------------------------------------------------------------
# Gram blocks, cross-Grams of two designs and Grams per group
# ----------------------------------------------------------------------

def _unsub(x: Any) -> tuple:
    """A design, a combination or a column subset as (parent, columns or None)."""
    x = unwrap(x)
    if isinstance(x, DesignColumns):
        return x._parent, x._cols
    return x, None


def _in_memory(x: Any) -> bool:
    return isinstance(x, (Design, DesignCombination, DesignColumns))


def _jspec(x: Any, cols: Any) -> tuple:
    """The joint rows of a design or a combination (without its outer scale) for ``_core.gram_sel``."""
    c = None if cols is None else np.ascontiguousarray(cols, dtype=np.int32)
    if isinstance(x, DesignCombination):
        (d1, s1), (d2, s2) = x._parts
        return (x.p, _terms(d1), s1, _terms(d2), s2, c)
    (d, s), = _parts(x)
    return (x.p, _terms(d), s, None, None, c)


def _quad_rows(x: Any, cols: np.ndarray, V: np.ndarray) -> tuple:
    """The joint rows of the columns `cols` of a design or a combination for a quadratic form in V, without the terms
    that have none of these columns or whose joint entries are all +0, and which of `cols` they have (a mask)."""
    _, t1, s1, t2, s2, _ = _jspec(x, None)
    wanted, at, q = np.zeros(x.p, dtype=bool), np.full(x.p, -1, dtype=np.int32), 0
    wanted[cols] = True
    same = x._skip(_QUAD, V) if isinstance(x, DesignCombination) else ()
    if t2 is None or [t[:2] for t in t1] == [t[:2] for t in t2]:
        terms = [k for k, (off, m, _) in enumerate(t1) if k not in same and wanted[off:off + m].any()]
    else:
        terms = range(len(t1))
    for k in terms:  # (the positions of the columns among those of the terms left)
        off, m, _ = t1[k]
        at[off:off + m] = np.arange(q, q + m)
        q += m
    if q < x.p:
        t1, t2 = (t and [(int(at[t[k][0]]), *t[k][1:]) for k in terms] for t in (t1, t2))
    left = at[cols] >= 0
    return (q, t1, s1, t2, s2, at[cols][left]), left


def _gram_sel(x: Any, cx: Any, y: Any = None, cy: Any = None, w: Any = None, codes: Any = None,
              G: int = 1) -> np.ndarray:
    """X[:, cx]' diag(w) Y[:, cy] (y None: X; cx, cy None: all the columns) for designs or combinations in
    memory, from the row entries of the selected columns only (core/rows.c, ``xtx_rows_gram_sel``); with
    ``codes`` (int32, one per row, 1..G; 0 leaves a row out) the G blocks, a (G, nx, ny) array. The outer
    scale of a combination becomes a weight when that cannot change the result (as ``crossprod``)."""
    def fold(z):
        nonlocal w
        if isinstance(z, DesignCombination) and z._outer is not None:
            if z._fold(weights=w):
                return z, z._outer
            return z._distributed(), None
        return z, None
    # (y and cy None: the symmetric product X[:, cx]' W X[:, cx])
    sym = y is None and (cy is None or (cx is not None and np.array_equal(cx, cy)))
    x, ox = fold(x)
    oy = ox
    if y is not None:
        y, oy = fold(y)
    if ox is not None and oy is not None:
        # Preserve the selected kernel's original (w * ox) * oy order.
        w = _core.scale_product(ox, oy) if w is None else _core.scale_product(w, ox, oy)
    elif ox is not None or oy is not None:
        o = ox if ox is not None else oy
        w = o if w is None else _core.scale_product(w, o)
    a = _jspec(x, cx)
    b = None if y is None else _jspec(y, cy)
    cb = None if (y is not None or sym or cy is None) else np.ascontiguousarray(cy, dtype=np.int32)
    if y is None and not sym and cy is None:
        cb = np.arange(x.p, dtype=np.int32)
    wv = None if w is None else np.ascontiguousarray(w, dtype=np.float64)
    grp = None if codes is None else np.ascontiguousarray(codes, dtype=np.int32)
    out = _core.gram_sel(x.n, a, b, wv, grp, int(G), n_threads(), cb)
    return out.transpose(0, 2, 1) if grp is not None else out.T


def _row_entries(D: Design) -> float:
    """The entries of a row of a structured design: per term, the product of its components' columns (one for a
    factor whose contrasts are an index map)."""
    a = 0.0
    for _off, _count, comps in D._core_terms():
        e = 1.0
        for c in comps:
            if c[0] == "f":
                e *= 1.0 if isinstance(c[4], tuple) else float(np.shape(c[4])[1])
            else:
                e *= float(np.shape(c[2])[1]) if np.ndim(c[2]) == 2 else 1.0
        a += e
    return a


def _sel_pays(x: Any, na: int, nb: int, w: Any, *, symmetric: bool = False) -> bool:
    """Ask the core whether to use the selected columns, estimating row cost only on demand."""
    full_fast = (isinstance(x, Design) and x._scale is None and x.structured
                 and (w is None or _core.all_finite(w)))
    if not full_fast:
        return True
    pp = float(x.p) * float(x.p)
    plan = _core.gram_select_plan(pp, na, nb, x.n, -1)
    if plan is not None:
        return plan
    # A symmetric numeric selection reads only its own columns.
    direct = symmetric and all(not c or (len(c) == 1 and c[0][0] == "n")
                               for _, _, c in x._core_terms())
    return _core.gram_select_plan(pp, na, nb, x.n, na if direct else _row_entries(x))


def _group_codes(by: Any, n: int) -> tuple:
    """(codes int32 1..G, G) of a Groups or of one label per row (the sorted labels)."""
    from ._groups import Groups, _by_codes
    from ._remote_groups import RemoteGroups

    if isinstance(by, RemoteGroups):
        raise TypeError("`by` is a grouping of a remote design: per-group Gram matrices need designs in memory.")
    if isinstance(by, Groups):
        if by.n != n:
            raise ValueError(f"`by` groups {by.n} rows, and the design has {n}.")
        return by._sum_codes(), by.G
    codes, G, _ = _by_codes(by, n)
    return codes, G


def crossprod(x: Any, other: Any = None, *, weights: Any = None, by: Any = None, groups: Any = None,
              max_size: float = _MAX_SIZE) -> np.ndarray:
    """The Gram matrix X' diag(weights) Y of designs in memory (Design, DesignCombination, DesignColumns), Y = X
    without ``other``; per group with ``by``. See :meth:`Design.crossprod`."""
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    if isinstance(other, (RemoteDesign, RemoteScaled)):
        raise TypeError("The cross-Gram of a design in memory and a remote design is not defined: their rows "
                        "do not correspond.")
    if other is not None and not _in_memory(other):
        raise TypeError("`other` must be a design in memory (a Design, a DesignCombination or columns D[:, j]); "
                        "for X'Y with an array, use `D.T @ Y`.")
    if other is not None and other.n != x.n:
        raise ValueError(f"The designs must have the same rows: {x.n} and {other.n}.")
    if by is None and (groups is not None):
        raise ValueError("`groups` goes with `by`.")
    w = _as_weights(weights, x.n)
    X, cx = _unsub(x)
    Y, cy = (None, cx) if other is None else _unsub(other)
    if Y is X:
        Y = None
        if cy is None and cx is not None:  # (all the columns of the same design: not the symmetric product)
            cy = np.arange(X.p)
    nx, ny = x.p, (x.p if other is None else other.p)
    if by is None:
        if Y is None and cx is None and cy is None:
            return X.crossprod(weights=w)
        if Y is None and not _sel_pays(X, nx, ny, w, symmetric=cx is cy):
            G = X.crossprod(weights=w)
            return G[np.ix_(np.arange(X.p) if cx is None else cx, np.arange(X.p) if cy is None else cy)]
        return _gram_sel(X, cx, Y, cy, w)
    codes, G = _group_codes(by, x.n)
    if groups is None:
        m = G
    else:
        sel = np.asarray(groups)
        if sel.ndim != 1 or sel.dtype.kind not in "iu":
            raise TypeError("`groups` must be integer positions of the groups (0-based, as rows of `by.levels`).")
        if sel.size and (sel.min() < 0 or sel.max() >= G):
            raise IndexError(f"`groups` must be within 0..{G - 1}.")
        m = len(sel)
    size = _core.group_size(m, nx, ny)
    if size > max_size:
        raise ValueError(f"The Gram matrices of {m} groups would hold {m} x {nx} x {ny} = {size:.4g} values "
                         f"({8 * size / 2**20:.4g} MiB), above max_size={max_size:.4g}: take the groups in batches "
                         "(`groups=`), or raise `max_size`.")
    if groups is not None:
        if len(np.unique(sel)) != m:
            raise ValueError("`groups` has a group twice.")
        recode = np.zeros(G + 1, dtype=np.int32)
        # Widen before adding one at the upper limit of a narrow integer dtype.
        recode[sel.astype(np.intp, copy=False) + 1] = np.arange(1, m + 1, dtype=np.int32)
        codes = recode[codes]
    out = _gram_groups_loop(X, Y, cx, cy, w, codes, m)
    return _gram_sel(X, cx, Y, cy, w, codes, m) if out is None else out


def _gram_groups_loop(X: Any, Y: Any, cx: Any, cy: Any, w: Any, codes: np.ndarray, G: int) -> Any:
    """Use the core's stable partition for a structured product or return None for the row kernel."""
    if (Y is not None or not _core.large_groups(X.n, G) or not isinstance(X, Design)
            or X._scale is not None or not X.structured):
        return None
    na = X.p if cx is None else len(cx)
    nb = na if cy is None else len(cy)
    plan = _core.gram_partition(X.p, na, nb, codes, G, w)
    if plan is None:
        return None
    order, cuts = plan
    a = np.arange(X.p) if cx is None else cx
    b = a if cy is None else cy
    out = np.zeros((G, na, nb))
    for k in range(G):
        r = order[cuts[k]:cuts[k + 1]]
        if r.size:
            Gk = X._rows(r).crossprod(weights=None if w is None else w[r])
            out[k] = Gk[np.ix_(a, b)]
    return out
