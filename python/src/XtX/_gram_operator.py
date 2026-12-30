"""The operator v -> (X'WX + diag(ridge)) v without the Gram matrix (R: gram_operator.R, gram_cells.R, gram_pairs.R).

A design of factors with treatment contrasts and of numeric variables has few distinct combinations of levels. The
weighted sums of products of its numeric variables within each combination (a cell) are enough for all the products,
which then read no row. With too many cells, additive factors use the sums by pair of levels, in a sparse triangle.
Other designs read their rows. What does not depend on the weights is kept in the design.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse

from ._numpy import floats, unwrap
from . import _core
from ._algebra import DesignCombination, _bounded, _jspec
from ._design import Design, design_finite, from_array, _vector
from ._diagonals import gram_diagonal
from ._graph import eager
from ._options import n_threads

_TOL = np.sqrt(np.finfo(np.float64).eps)


@eager
def gram_operator(x: Any, *, weights: Any = None, ridge: Any = 0, blocks: bool = True, rhs: Any = None) -> GramOperator:
    """Multiply by a weighted Gram matrix without forming it.

    The operator stands for X'WX + diag(ridge). It serves iterative solvers, such as conjugate gradients, when `x`
    has too many columns for its Gram matrix. With fewer, ``x.crossprod(weights=w)`` and a direct solver are simpler
    and faster.

    Parameters
    ----------
    x
        A design in memory or a numeric matrix, finite and not empty.
    weights
        Optional finite weights, one per row. With a negative weight, ``precondition()`` raises an error.
    ridge
        A non-negative number, or one per column, added to the diagonal.
    blocks
        Whether ``precondition()`` uses the factors of the design, and not only the diagonal.
    rhs
        Optional vector or matrix with one row per row of `x`, for the attribute ``transpose``. It is not weighted:
        give ``w * y`` for the right-hand side of a weighted regression.

    Returns
    -------
    An object with

    * ``mult(v)``, or ``A @ v``: the product with a vector of one value per column of `x`, or a matrix of several.
      SciPy takes the object as an operator, as in ``scipy.sparse.linalg.cg(A, b)``;
    * ``precondition(r)``: an approximate solution of the system with right-hand side ``r``, for a solver to start
      from at each step. It is exact for some designs, such as one factor and its interactions;
    * ``diagonal``: the diagonal of X'WX + diag(ridge);
    * ``transpose``: X' rhs, or None;
    * ``compact``: whether the products use sums by levels of the factors, and no longer read the rows;
    * ``cells``: the number of combinations of levels of these sums, or None.

    Notes
    -----
    The sums by levels need an intercept, factors with treatment contrasts, and a main effect for every factor and
    numeric variable. They are used when they save work. For new weights, make another operator from the same
    design, which keeps the layout of the sums.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": [1.0, 2.0, 4.0, 3.0, 5.0, 1.0] * 4, "g": list("abcabc") * 4})
    >>> D = model_matrix("~ x * g", d, materializer=XtX.FormulaicMaterializer)
    >>> y = np.arange(24.0)
    >>> A = XtX.gram_operator(D, rhs=y)
    >>> A.cells
    3
    >>> b = A.precondition(A.transpose)
    >>> bool(np.allclose(A.mult(b), D.T @ y))
    True
    """
    x = unwrap(x)
    from ._remote import _RemoteRows

    if isinstance(x, _RemoteRows):
        raise NotImplementedError("gram_operator() needs a design in memory.")
    if not isinstance(blocks, (bool, np.bool_)):
        raise TypeError("`blocks` must be True or False.")
    x = from_array(x)
    if not (x.n and x.p and design_finite(x)):
        raise ValueError("`x` must be a finite design with rows and columns.")
    if weights is not None:
        weights = np.array(_vector(weights, x.n, "weights"))  # (a copy: the products read them later)
    ridge = np.array(_vector(np.full(x.p, ridge) if np.ndim(ridge) == 0 else ridge, x.p, "ridge"))
    if np.any(ridge < 0):
        raise ValueError("`ridge` must be non-negative.")
    if rhs is not None:
        rhs = _operand(rhs, x.n, "rhs")
    return GramOperator(x, weights, ridge, bool(blocks), rhs)


def _operand(v: Any, n: int, what: str) -> np.ndarray:
    """v as finite doubles: a vector of length n or a matrix with n rows."""
    a = np.asfortranarray(floats(v, f"`{what}`"))
    if a.ndim not in (1, 2) or a.shape[0] != n:
        raise ValueError(f"`{what}` must be a numeric vector of length {n} or a matrix with {n} rows.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"`{what}` must be finite.")
    return a


class GramOperator:
    """The operator X'WX + diag(ridge): see :func:`gram_operator`."""

    def __init__(self, x: Any, weights: np.ndarray | None, ridge: np.ndarray, blocks: bool, rhs: np.ndarray | None):
        self._x, self._weights, self._ridge = x, weights, ridge
        self.shape = (x.p, x.p)
        self.cells: int | None = None
        self.transpose: np.ndarray | None = None
        layout = _layout(x)
        moments = None
        self._pairs = _pair_gram(layout, weights, x.p) if isinstance(layout, _Pairs) else None
        self._cells = layout if isinstance(layout, _Cells) else None
        if self._cells is not None:
            c = self._cells
            Y = None if rhs is None else rhs.reshape(x.n, -1, order="F")
            moments, d, product = _core.cell_moments(x.p, c.index, c.tag, c.map, c.basis, weights, Y)
            self.cells = c.index.shape[1]
            self._moments = moments
            if rhs is not None:
                self.transpose = product[:, 0] if rhs.ndim == 1 else product
        else:
            d = self._pairs[1] if self._pairs is not None else gram_diagonal.__wrapped__(x, weights=weights)
            if rhs is not None:
                self.transpose = x.T @ rhs
        self.compact = self._cells is not None or self._pairs is not None
        self.diagonal = d + ridge
        if not np.all(np.isfinite(self.diagonal)):
            raise ValueError("The diagonal of the Gram matrix is not finite.")
        self._apply: Callable | None = None
        if weights is None or weights.min() >= 0:
            if blocks and self._cells is not None:
                self._apply = _cell_precondition(self._cells, moments, ridge)
            if self._apply is None:
                self._apply = _precondition(d, ridge, _blocks(x) if blocks else [])

    @eager
    def mult(self, v: Any) -> np.ndarray:
        """The product (X'WX + diag(ridge)) v, for a vector or a matrix."""
        v = _operand(v, self.shape[0], "v")
        B = v.reshape(len(v), -1, order="F")
        if self._cells is not None:
            out = _core.cell_mult(len(self._cells.root), len(v), self._cells.index, self._cells.tag, self._moments,
                                  self._ridge, B)
        elif self._pairs is not None:
            H, d = self._pairs
            out = H @ B + H.T @ B + (d + self._ridge)[:, None] * B
        else:
            out = _row_product(self._x, self._weights, B) + self._ridge[:, None] * B
        return out[:, 0] if v.ndim == 1 else out

    # SciPy's names: `A` is an operator for scipy.sparse.linalg.cg(A, b)
    dtype = np.dtype(np.float64)
    matvec = rmatvec = __matmul__ = mult

    @eager
    def precondition(self, r: Any) -> np.ndarray:
        """An approximate solution v of (X'WX + diag(ridge)) v = r, for a vector or a matrix."""
        if self._apply is None:
            raise ValueError("precondition() needs non-negative weights.")
        r = _operand(r, self.shape[0], "r")
        out = self._apply(r.reshape(len(r), -1, order="F"))
        return out[:, 0] if r.ndim == 1 else out

    def __repr__(self) -> str:
        how = f"{self.cells} cells" if self.cells else "pairs of levels" if self.compact else "rows"
        return f"<XtX Gram operator: {self.shape[0]} x {self.shape[1]}, from {how}>"


def _row_product(x: Any, w: np.ndarray | None, B: np.ndarray) -> np.ndarray:
    """X'W(X B) from the rows."""
    whole = x._structure is not None if isinstance(x, Design) else (
        isinstance(x, DesignCombination) and x._outer is None)
    if whole and _bounded(x):
        return _core.gram_many(x.n, _jspec(x, None), w, B, n_threads())
    z = x @ B
    return x.T @ np.asfortranarray(z if w is None else w[:, None] * z)


# ----------------------------------------------------------------------
# Sums by cell or by pair of levels: what does not depend on the weights
# ----------------------------------------------------------------------


class _Cells:
    """The observed combinations of the factors' levels.

    Each column of ``index`` is a cell, and gives the coefficients (from 1, 0 for none) that its rows use: row j
    multiplies column ``tag[j]`` (from 1) of the basis, which is 1 and the products of numeric variables that have
    their own coefficients (``root``, the positions of these columns). ``map``: the cell of each row, from 1."""

    def __init__(self, index, tag, map, basis, root, groups):
        self.index, self.tag, self.map, self.basis, self.root, self.groups = index, tag, map, basis, root, groups


class _Pairs:
    """Additive factors: per factor, the coefficients of each level (``groups``: as in :class:`_Cells`)."""

    def __init__(self, groups, keys, levels, basis, root, work):
        self.groups, self.keys, self.levels, self.basis, self.root, self.work = groups, keys, levels, basis, root, work
        self.pattern: Any = None  # _pair_pattern(), once (False: the pairs do not save work)


def _layout(x: Any) -> _Cells | _Pairs | None:
    if not (isinstance(x, Design) and x._structure is not None and x._scale is None and x.structured):
        return None
    if "gram_layout" not in x._cache:
        x._cache["gram_layout"] = _make_layout(x)
    return x._cache["gram_layout"]


def _make_layout(x: Design) -> _Cells | _Pairs | None:
    terms = [t for t in x._structure.terms if t.components]
    ones = [t for t in x._structure.terms if not t.components]
    if len(ones) != 1 or not terms:
        return None
    # the factors, all with treatment contrasts: one level without a column
    factors: dict[int, Any] = {}
    for t in terms:
        for c in t.components:
            if c.kind != "f":
                continue
            if c.cmap is None or np.sum(c.cmap < 0) != 1:
                return None
            if not np.array_equal(factors.setdefault(c.var, c).cmap, c.cmap):
                return None
    if not factors:
        return None
    ids = list(factors)
    active = np.array([[any(c.var == f for c in t.components) for t in terms] for f in ids])  # factors x terms
    degree = active.sum(axis=0)
    single = np.array([len(t.components) == 1 for t in terms])
    if np.any(active[:, single].sum(axis=1) != 1):
        return None
    # Every product of numeric variables needs coefficients that all the cells share.
    numeric = [tuple(c.var for c in t.components if c.kind == "n") for t in terms]
    pure = [j for j in range(len(terms)) if not degree[j]]
    shared = {(): 0}
    for i, j in enumerate(pure):
        if shared.setdefault(numeric[j], i + 1) != i + 1:
            return None
    if any(key not in shared for key in numeric):
        return None
    width = np.array([1] + [terms[j].count for j in pure])
    start = np.cumsum(width) - width
    source = np.array([shared[key] for key in numeric])
    root = np.concatenate([[ones[0].off]] + [np.arange(terms[j].off, terms[j].off + terms[j].count) for j in pure])
    n, q, k = x.n, len(root), 1 + int(width[source].sum())
    keys, levels = [factors[f].codes for f in ids], np.array([len(factors[f].cmap) for f in ids])
    # The work of a product: the terms that the rows read, or those of the cells and their q x q moments. The search
    # for cells stops as soon as they cannot save work.
    row_work, cell_work = 2 * n * k, 2 * k + q * q
    limit = (row_work - n * len(ids)) // cell_work
    found = _core.cell_map(keys, levels.astype(np.int32), int(limit)) if limit >= 1 else None
    pairs = False
    if found is None and len(ids) > 1 and degree.max() == 1:
        widths = active @ width[source]
        edges = sum(int(widths[a] * widths[b]) * min(n, int(levels[a]) * int(levels[b]))
                    for a in range(len(ids)) for b in range(a))
        pairs = 2 * edges < n * int(widths.sum())  # (a pair of coefficients is used twice)
    if found is None and not pairs:
        return None
    basis = []
    for j in pure:
        cols = [None]
        for c in terms[j].components:
            v = [np.ascontiguousarray(c.values[:, h]) for h in range(c.values.shape[1])]
            cols = [z if a is None else a * z for z in v for a in cols]
        basis += cols

    def columns(t: Any, column_of: dict[int, np.ndarray], size: int) -> np.ndarray:
        """The coefficients (from 1) of a term: a row per numeric column and a column per cell or level."""
        pos, offsets, stride = np.zeros(size, dtype=np.int64), np.zeros(1, dtype=np.int64), 1
        missing = np.zeros(size, dtype=bool)
        for c in t.components:  # (the first varies fastest)
            if c.kind == "f":
                code = column_of[c.var]
                missing |= code < 0
                pos += stride * code
            else:
                offsets = np.add.outer(stride * np.arange(len(c.names)), offsets).ravel()
            stride *= len(c.names)
        return np.where(missing, 0, t.off + offsets[:, None] + pos + 1)

    if pairs:
        groups = []
        for f in ids:
            own = [j for j in range(len(terms)) if active[ids.index(f), j]]
            index = np.vstack([columns(terms[j], {f: factors[f].cmap}, len(factors[f].cmap)) for j in own])
            tag = np.concatenate([start[source[j]] + 1 + np.arange(width[source[j]]) for j in own])
            groups.append((index, tag))
        return _Pairs(groups, keys, levels, basis, root, row_work)
    cell_of, first = found
    codes = {f: factors[f].cmap[factors[f].codes[first] - 1] for f in ids}
    index = np.vstack([np.full((1, len(first)), ones[0].off + 1)] + [columns(t, codes, len(first)) for t in terms])
    tag = np.concatenate([[1]] + [start[s] + 1 + np.arange(width[s]) for s in source])
    of_term = np.concatenate([[-1]] + [np.full(width[s], j) for j, s in enumerate(source)])
    groups = _factorials(x.p, terms, index, tag, of_term, active, [codes[f] for f in ids], levels, root)
    return _Cells(np.asfortranarray(index, dtype=np.int32), tag.astype(np.int32), cell_of, basis, root, groups)


# ----------------------------------------------------------------------
# Preconditioners
# ----------------------------------------------------------------------


def _factorials(p: int, terms: list, index: np.ndarray, tag: np.ndarray, of_term: np.ndarray, active: np.ndarray,
                codes: list, levels: np.ndarray, root: np.ndarray) -> list[dict] | None:
    """The complete factorials of a design, or None.

    In a complete factorial, the coefficients other than the shared ones can be replaced by one deviation from them
    per cell, whose Gram matrix is block diagonal. The inverse change of basis is inclusion-exclusion over the
    subsets of factors (``map``: signed positions). Crossed factors are one factorial, additive ones one each."""
    degree = active.sum(axis=0)
    crossed = degree.max() > 1
    order = np.concatenate([[0], degree])[of_term + 1]  # the number of factors of each row of index
    parity = np.ones(p, dtype=np.int64)  # the sign of a coefficient, from this number
    for t, d in zip(terms, degree):
        parity[t.off:t.off + t.count] = 1 - 2 * (d % 2)
    out = []
    for part in ([list(range(len(codes)))] if crossed else [[i] for i in range(len(codes))]):
        by = None
        first = np.arange(index.shape[1])
        if len(codes) > len(part):
            _, first, by = np.unique(codes[part[0]], return_index=True, return_inverse=True)
        if len(first) != np.prod(levels[part].astype(float)):
            return None
        rows = np.flatnonzero(np.concatenate([[False], active[part].any(axis=0)])[of_term + 1])
        local = np.unique(tag[rows])
        count = 2**len(part) - 1
        if np.any(np.bincount(tag[rows])[local] != count):
            return None
        cells = np.flatnonzero((index[np.ix_(rows, first)] != 0).any(axis=0))
        if len(cells) != len(first) - 1:
            return None
        at = index[:, first[cells]]
        target = np.zeros((len(local), len(cells)), dtype=np.int64)  # the coefficient with the most factors
        for j in rows[np.argsort(order[rows], kind="stable")]:
            i = np.searchsorted(local, tag[j])
            target[i] = np.where(at[j] != 0, at[j], target[i])
        dest = target.ravel(order="F") - 1
        if np.any(dest < 0) or len(np.unique(dest)) != len(dest):
            return None
        signs = None
        if crossed:
            lookup = np.zeros(p, dtype=np.int64)
            lookup[dest] = np.arange(1, len(dest) + 1)
            signs = np.zeros((count, len(dest)), dtype=np.int32, order="F")
            for i, u in enumerate(local):
                a = at[rows[tag[rows] == u]]
                signs[:, i::len(local)] = np.where(a != 0, lookup[a - 1] * parity[a - 1] * parity[target[i] - 1], 0)
        out.append({"dest": dest, "local": local - 1, "by": by, "cells": cells, "map": signs})
    every = np.concatenate([root] + [g["dest"] for g in out])
    return out if len(every) == p and len(np.unique(every)) == p else None


def _cell_precondition(c: _Cells, moments: np.ndarray, ridge: np.ndarray) -> Callable | None:
    """Solve with the shared coefficients and each factorial, exactly but for the terms between additive factors.
    None when a block is close to singular."""
    if c.groups is None:
        return None
    root, q = c.root, len(c.root)
    A = moments.sum(axis=1).reshape(q, q) + np.diag(ridge[root])

    def inverse(S: np.ndarray) -> np.ndarray | None:
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return None
        if np.any(np.diag(L)**2 <= _TOL * np.diag(A)):
            return None
        L = np.linalg.inv(L)
        return L.T @ L

    common = inverse(A)
    if common is None:
        return None
    parts = []
    for g in c.groups:
        dest, j, m, l = g["dest"], g["local"], len(g["cells"]), len(g["local"])
        if g["map"] is not None and np.any(ridge[dest] != 0):  # (a penalty that the change of basis would couple)
            return None
        M = moments if g["by"] is None else np.array([np.bincount(g["by"], weights=z) for z in moments])
        M = M[:, g["cells"]].reshape(q, q, m, order="F")
        B = M[np.ix_(j, j)].copy(order="F")
        B[np.arange(l), np.arange(l)] += ridge[dest].reshape(l, m, order="F")
        L = _core.cell_factor(m, l, B.reshape(l * l, m, order="F"))
        if L is None:
            return None
        C = M[j].transpose(0, 2, 1).reshape(l * m, q, order="F")
        B = _core.cell_solve(m, l, L, C)
        S = inverse(A - C.T @ B)
        if S is None:
            return None
        if g["map"] is not None:
            B = _core.cell_transform(g["map"], B, False)
        parts.append((dest, g["map"], m, l, L, B, S))

    def apply(r: np.ndarray) -> np.ndarray:
        z = np.empty_like(r)
        base = r[root]
        z[root] = (1 - len(parts)) * (common @ base)  # (counted once per part below)
        for dest, signs, m, l, L, B, S in parts:
            v = np.asfortranarray(r[dest])
            b = S @ (base - B.T @ v)
            u = _core.cell_solve(m, l, L, v if signs is None else _core.cell_transform(signs, v, True))
            if signs is not None:
                u = _core.cell_transform(signs, u, False)
            z[root] += b
            z[dest] = u - B @ b
        return z

    return apply


def _blocks(x: Any) -> list[tuple[int, np.ndarray]]:
    """Per factor, or factor times a numeric variable, the columns of its levels and the column that they partition
    (the intercept or the variable)."""
    if not isinstance(x, Design) or x._structure is None:
        return []
    alone = {t.components[0].var if t.components else None: t.off for t in x._structure.terms
             if t.count == 1 and len(t.components) <= 1 and all(c.kind == "n" for c in t.components)}
    out = []
    for t in x._structure.terms:
        f = [c for c in t.components if c.kind == "f"]
        rest = [c for c in t.components if c.kind == "n"]
        if len(f) != 1 or len(rest) > 1 or f[0].cmap is None or any(len(c.names) != 1 for c in rest):
            continue
        base = alone.get(rest[0].var if rest else None)
        if base is not None:
            out.append((base, np.arange(t.off, t.off + t.count)))
    return out


def _precondition(d: np.ndarray, ridge: np.ndarray, blocks: list) -> Callable:
    """Divide by the diagonal, after eliminating from each block the column that its indicators partition: what is
    left of the block is a diagonal minus a matrix of rank one."""
    D = d + ridge
    D[D <= 0] = 1
    parts = []
    for k, j in blocks:
        c = d[j]
        ratio = c / D[j]
        denom = D[k] - np.sum(c * ratio)
        if denom > _TOL * D[k]:
            parts.append((j, k, c, ratio, denom))

    def apply(r: np.ndarray) -> np.ndarray:
        z = r / D[:, None]
        for j, k, c, ratio, denom in parts:
            t = z[j] - np.outer(ratio, r[k] / D[k])
            t += np.outer(ratio, c @ t / denom)
            z[j] = t
            z[k] -= c @ t / D[k]
        return z

    return apply


# ----------------------------------------------------------------------
# Pairs of levels
# ----------------------------------------------------------------------


def _pair_gram(layout: _Pairs, w: np.ndarray | None, p: int) -> tuple | None:
    """X'WX as its strict upper triangle (sparse) and its diagonal, or None."""
    if layout.pattern is None:
        layout.pattern = _pair_pattern(layout, p) or False
    if layout.pattern is False:
        return None
    H, on_diagonal, diagonal, blocks = layout.pattern
    values = _core.pair_moments(len(layout.keys[0]), layout.basis, w, blocks)
    d = np.zeros(p)
    d[on_diagonal] = values[diagonal]
    data = values[H.data]
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(data))):
        return None
    return scipy.sparse.csc_matrix((data, H.indices, H.indptr), shape=(p, p)), d


def _pair_pattern(layout: _Pairs, p: int) -> tuple | None:
    """Where each sum goes in the triangle (a matrix of positions in the sums), and the blocks of sums that the core
    computes. None when the triangle has more terms than the rows."""
    q, root = len(layout.root), layout.root + 1
    left = layout.work
    size = 0
    rows, cols, at, blocks = [], [], [], []

    def block(m: int, ids: tuple, index: np.ndarray, tag: np.ndarray, other: np.ndarray, other_tag: np.ndarray,
              lower: bool) -> bool:
        """The products of the coefficients `index` with `other` in m groups (lower: those of a symmetric block
        once)."""
        nonlocal left, size
        coordinates: dict[int, int] = {}
        for a in range(len(tag)):
            for b in range(a + 1 if lower else len(other_tag)):
                i, j = index[a], other[b]
                keep = np.flatnonzero((i != 0) & (j != 0))
                if not len(keep):
                    continue
                i, j = i[keep], j[keep]
                left -= 2 * len(i) - np.sum(i == j)
                if left <= 0:
                    return False
                lo, hi = sorted((int(tag[a]), int(other_tag[b])))
                c = coordinates.setdefault(lo + (hi - 1) * q, len(coordinates))
                rows.append(np.minimum(i, j) - 1)
                cols.append(np.maximum(i, j) - 1)
                at.append(size + c * m + keep)
        if coordinates:
            blocks.append((m, np.array(list(coordinates), dtype=np.int32), *ids))
            size += m * len(coordinates)
        return True

    none = (None, None, None, 0, 0)
    tags = np.arange(1, q + 1)
    if not block(1, none, root[:, None], tags, root[:, None], tags, True):
        return None
    for i, (index, tag) in enumerate(layout.groups):
        m, ids = index.shape[1], (layout.keys[i], None, None, 0, 0)
        # a coefficient of a level is in the block of its factor, with the others of the level and the shared ones
        if not (block(m, ids, index, tag, index, tag, True)
                and block(m, ids, index, tag, np.repeat(root[:, None], m, axis=1), tags, False)):
            return None
        for j in range(i):
            a, b, ids = _pair_map(layout, i, j)
            other, other_tag = layout.groups[j]
            if not block(len(a), ids, index[:, a], tag, other[:, b], other_tag, False):
                return None
    rows, cols, at = np.concatenate(rows), np.concatenate(cols), np.concatenate(at)
    on = rows == cols
    H = scipy.sparse.csc_matrix((at[~on], (rows[~on], cols[~on])), shape=(p, p))
    return H, rows[on], at[on], blocks


def _pair_map(layout: _Pairs, i: int, j: int) -> tuple:
    """The observed pairs of levels of two factors, and the pair of each row for the core: by a table of the pairs,
    or by row when that is smaller."""
    x, y = layout.keys[i], layout.keys[j]
    n, na, nb = len(x), int(layout.levels[i]), int(layout.levels[j])
    found = _core.cell_map([x, y], np.array([na, nb], dtype=np.int32), n - 1) if n > 1 else None
    of_row, first = (np.arange(1, n + 1, dtype=np.int32), np.arange(n)) if found is None else found
    a, b = x[first] - 1, y[first] - 1
    if na * nb >= n:
        return a, b, (of_row, None, None, 0, 0)
    table = np.zeros(na * nb, dtype=np.int32)
    table[a + b * na] = np.arange(1, len(a) + 1)
    return a, b, (table, x, y, na, nb)
