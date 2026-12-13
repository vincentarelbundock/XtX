"""The design matrix object and the public functions."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from . import _core, _ops, _rows
from . import _formulaic as F

_THREADS: list[int | float | None] = [None]


def _max_threads() -> int:
    m = _core.max_threads()
    lim = os.environ.get("OMP_THREAD_LIMIT")
    if lim and lim.isdigit() and int(lim) > 0:
        m = min(m, int(lim))
    return max(1, m)


def _resolve_threads(n: float) -> int:
    if not (isinstance(n, (int, float)) and not isinstance(n, bool)) or n < 0 or (n >= 1 and n != round(n)):
        raise ValueError("`n` must be a number of threads (0 for all of them) or a fraction strictly between 0 and 1.")
    m = _max_threads()
    if n == 0:
        return m
    if n < 1:
        return max(1, math.ceil(m * n))
    return min(int(n), m)


def threads(n: float | None = None) -> int:
    """Get or set the number of threads of XtX's kernels.

    With no argument, return the number of threads in use (by default half
    of those available). With `n`, set it: a count, 0 for all the threads,
    or a fraction strictly between 0 and 1 of them. Results are the same
    for a given number of threads, whatever the machine.
    """
    if n is None:
        cur = _THREADS[0]
        return _resolve_threads(0.5 if cur is None else cur)
    _THREADS[0] = _resolve_threads(n)
    return _THREADS[0]


def _as_float_matrix(y: Any, n: int, what: str) -> tuple[np.ndarray, bool]:
    """y as an n x K float64 Fortran matrix, and whether it was a vector."""
    if hasattr(y, "to_numpy"):
        y = y.to_numpy()
    a = np.asarray(y, dtype=np.float64)
    vec = a.ndim == 1
    if vec:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or a.shape[0] != n:
        raise ValueError(f"`{what}` must have one row per row of the design ({n}).")
    return np.asfortranarray(a), vec


def _as_weights(w: Any, n: int) -> np.ndarray | None:
    if w is None:
        return None
    if hasattr(w, "to_numpy"):
        w = w.to_numpy()
    a = np.ascontiguousarray(np.asarray(w, dtype=np.float64).reshape(-1))
    if a.shape[0] != n:
        raise ValueError(f"`weights` must have one value per row of the design ({n}).")
    return a


_OUTPUTS = ("pandas", "numpy", "sparse", "narwhals")


def _reduction_axis(axis, weights):
    if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool):
        raise TypeError("axis must be an integer")
    if axis not in (-2, -1, 0, 1):
        raise ValueError("axis out of bounds for a two-dimensional design")
    if axis in (-1, 1) and weights is not None:
        raise ValueError("weights are only supported for column reductions (axis=0)")
    return int(axis) % 2


def _dense_gram(X, w):
    """Use range-aware row products for exceptional magnitudes."""
    if w is None:
        return X.T @ X
    if _core.in_range(w, 1e-100, 1e100) and _core.in_range(X, 1e-200, 1e200):
        return X.T @ (X * w[:, None])
    return _rows.dense_weighted_gram(X, w, threads())



def _row_positions(i: Any, n: int) -> np.ndarray:
    """The positions (intp, valid) of the rows selected by `i`, as ``D[i]`` reads it."""
    if isinstance(i, list) or hasattr(i, "to_numpy"):
        i = np.asarray(i.to_numpy() if hasattr(i, "to_numpy") else i)
        if i.size == 0:
            i = i.astype(np.intp)
    if isinstance(i, slice):
        rows = np.arange(*i.indices(n), dtype=np.intp)
    else:
        i = np.asarray(i)
        if i.dtype.kind == "b":
            if i.shape != (n,):
                raise IndexError("A boolean index must have one value per row.")
            rows = np.flatnonzero(i)
        elif i.dtype.kind in "iu" and i.ndim <= 1:
            if np.any(i >= n) or (i.dtype.kind == "i" and np.any(i < -n)):
                raise IndexError("Row index out of bounds.")
            rows = i.astype(np.intp)
            rows[rows < 0] += n
        else:
            raise IndexError("Select rows with a slice, integers or a boolean mask.")
    return np.ascontiguousarray(np.atleast_1d(rows), dtype=np.intp)


class Design:
    """A model matrix, described by its terms instead of stored.

    Built by :func:`design_matrix`. The matrix is identical, bit for bit, to
    formulaic's ``model_matrix()`` (``np.asarray(D)`` forms it). Products
    with it -- ``D @ B``, ``D.T @ Y``, ``D.crossprod()``, ``D.sum()``,
    :func:`quadratic_diagonal`, :func:`design_statistic` -- are computed from
    the factor codes and numeric columns without forming it; they agree
    with the products of the dense matrix up to rounding.

    Rows can be selected, ``D[i]``, and scaled, ``s * D``, without forming
    the matrix (see :meth:`__getitem__` and :meth:`__mul__`); so can
    columns, ``D[:, j]`` (a :class:`DesignColumns`), and two designs can be
    combined, ``D1 - D0`` (a :class:`DesignCombination`). :func:`qr`
    gives its QR factorization and :func:`design_groups` groups its rows.

    Attributes
    ----------
    n, p : int
        The number of rows and columns of the matrix (``shape`` is ``(n, p)``).
    columns : list of str
        The column names, those of formulaic's matrix.
    model_spec : formulaic.ModelSpec or None
        What :meth:`with_data` applies to new data (None for a design made
        from a numeric matrix).
    index :
        The row index of the data (pandas), or None.
    structured : bool
        Whether the products use the structured kernels (see the property).
    """

    __array_priority__ = 100
    # numpy defers `x * D` (x a numpy scalar or array) to D.__rmul__
    __array_ufunc__ = None

    def __init__(self, structure: F.Structure | None = None, dense: np.ndarray | None = None,
                 names: list[str] | None = None, spec: Any = None, index: Any = None,
                 dtypes: list[np.dtype] | None = None, backend: Any = None):
        self._structure = structure
        self._dense = dense
        self._dtypes = dtypes
        self._backend = structure.backend if structure is not None else backend
        if structure is not None:
            self.n = structure.n
            self.p = len(structure.names)
            self.columns = list(structure.names)
            self.model_spec = structure.spec
            self.index = structure.index
        else:
            self.n, self.p = dense.shape
            self.columns = list(names) if names is not None else [f"x{j}" for j in range(self.p)]
            self.model_spec = spec
            self.index = index
        self._cache: dict[str, Any] = {}
        self._scale: np.ndarray | None = None  # one factor per row, or None for 1
        # dense storage that may alias the caller's array (qr() then factors a copy): storage passed to the
        # constructor is, unless XtX allocated it (then marked owned)
        self._shared = dense is not None
        # what column() reads: (data, positions in it of the rows the design kept, positions among those of the
        # rows selected by D[i] or None, context); the data by reference, not copied
        self._src: tuple | None = None
        if structure is not None and structure.data is not None and structure.kept is not None:
            self._src = (structure.data, structure.kept, None, structure.context)

    # ------------------------------------------------------------------
    # The structure
    # ------------------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.p)

    def __len__(self) -> int:
        return self.n

    def _threads(self) -> int:
        return threads()

    def _core_terms(self) -> list:
        terms = self._cache.get("core_terms")
        if terms is None:
            terms = [t.core() for t in self._structure.terms]
            self._cache["core_terms"] = terms
        return terms

    def _info(self) -> list[_ops.TermInfo]:
        info = self._cache.get("info")
        if info is None:
            colmaps = _core.colmaps(self.n, self.p, self._core_terms())
            info = [_ops.TermInfo(t, m) for t, m in zip(self._structure.terms, colmaps)]
            self._cache["info"] = info
        return info

    @property
    def structured(self) -> bool:
        """Do the products use the structured kernels? False for a dense
        design, or when a variable is not finite or so large that
        regrouping the products could overflow. The products then go
        row by row through the entries of each row that can be non-zero
        (the row-entry kernels of the C core, shared with R), with the
        missing values and infinities of the dense matrix, and its products
        up to rounding."""
        if self._scale is not None:
            return self._unscaled().structured
        if self._structure is None:
            return False
        ok = self._cache.get("struct_ok")
        if ok is None:
            ok = _core.struct_ok(self.n, self.p, self._core_terms(), self._structure.nvar, float(2**23))
            self._cache["struct_ok"] = ok
        return ok

    def _fill_rows(self, i0: int, i1: int) -> np.ndarray:
        if self._scale is not None:
            return self._scale[i0:i1, None] * self._unscaled()._fill_rows(i0, i1)
        if self._dense is not None:
            return self._dense[i0:i1]
        if i0 == 0 and i1 == self.n:
            return _core.fill(self.n, self.p, self._core_terms(), self._threads())
        terms = []
        for t in self._structure.terms:
            off, count, comps = t.core()
            sub = []
            for c in comps:
                if c[0] == "f":
                    sub.append(("f", c[1], np.ascontiguousarray(c[2][i0:i1]), c[3], c[4]))
                else:
                    sub.append(("n", c[1], np.asfortranarray(c[2][i0:i1])))
            terms.append((off, count, sub))
        return _core.fill(i1 - i0, self.p, terms, self._threads())

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------

    def to_numpy(self) -> np.ndarray:
        """The dense matrix (n x p, float64)."""
        if self._scale is not None:
            return self._scale[:, None] * self._unscaled().to_numpy()
        if self._dense is not None:
            return np.array(self._dense, dtype=np.float64)
        return self._fill_rows(0, self.n)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if copy is False:
            if self._dense is None or self._scale is not None or (
                dtype is not None and np.dtype(dtype) != self._dense.dtype
            ):
                raise ValueError("Cannot convert this design without a copy")
            v = self._dense.view()
            # storage the design owns is changed only through it
            v.flags.writeable = self._shared and self._dense.flags.writeable
            return v
        X = self.to_numpy()
        return X if dtype is None else X.astype(dtype, copy=False)

    def to_formulaic(self, output: str | None = None) -> Any:
        """The dense matrix as formulaic's ``ModelMatrix``: what
        ``model_matrix(formula, data, output=output).rhs`` returns, with the
        same values, column names, dtypes, index and ``model_spec``.

        The values are always those of the design's float64 matrix,
        ``np.asarray(D)`` (see :func:`design_matrix`: interactions of narrow
        integer or ``float32`` variables are computed in float64, where
        formulaic computes them in the narrow dtype). So a column that is a
        product involving a numeric variable (``a:b``, ``f:a``) is always
        float64, whatever the data; a column that is one factor's own values
        (a numeric variable alone, a categorical's dummies or their products)
        keeps formulaic's dtype, as its values are the same. The
        ``"numpy"`` and ``"sparse"`` outputs have one dtype, the common type
        of the columns'.

        ``output`` is ``"pandas"`` (a data frame), ``"numpy"``, ``"sparse"``
        (a SciPy CSC matrix) or ``"narwhals"`` (a data frame of the type of
        the data, such as polars); by default, the output of the design's
        model spec, as formulaic chooses it for the data.
        """
        from formulaic import ModelMatrix

        if self._scale is not None:
            raise ValueError("a scaled design is not a formulaic model matrix; use `np.asarray(D)`.")
        spec = self.model_spec
        if output is None:
            output = spec.output if spec is not None and spec.output in _OUTPUTS else "pandas"
        if output not in _OUTPUTS:
            raise ValueError(f"`output` must be one of {', '.join(map(repr, _OUTPUTS))}.")
        if output == "narwhals" and self._backend is None:
            raise ValueError('`output="narwhals"` needs a design built from a data frame narwhals supports, '
                             'such as polars; for pandas data, use "pandas".')
        X = None if output == "sparse" else self.to_numpy()
        if self._structure is not None:
            dtypes = self._structure.column_dtypes(output)
        elif self._dtypes is not None and output in ("pandas", "narwhals"):
            dtypes = self._dtypes
        else:
            dtypes = [np.dtype(np.float64)] * self.p
        if output == "pandas":
            m = pd.DataFrame(X, columns=self.columns, index=self.index)
            cast = {nm: dt for nm, dt in zip(self.columns, dtypes) if dt != np.float64}
            if cast:
                m = m.astype(cast)
        elif output == "narwhals":
            import narwhals as nw

            cols = {nm: X[:, j].astype(dt) for j, (nm, dt) in enumerate(zip(self.columns, dtypes))}
            m = nw.from_dict(cols, backend=self._backend).to_native()
        else:
            dt = np.result_type(*dtypes) if dtypes else np.dtype(np.float64)
            if output == "numpy":
                m = np.ascontiguousarray(X, dtype=dt)
            else:
                m = self._to_csc(dt)
        if spec is not None and spec.output != output:
            spec = spec.update(output=output)
        return ModelMatrix(m, spec=spec)

    def to_sparse(self, format: str = "csc") -> Any:
        """The matrix as a SciPy sparse matrix, without forming the dense one.

        Parameters
        ----------
        format : {"csc", "csr"}
            Compressed sparse columns (built directly from the rows'
            entries) or rows (converted from it).

        Returns
        -------
        scipy.sparse.csc_matrix or scipy.sparse.csr_matrix
            The ``n x p`` float64 matrix ``scipy.sparse.csc_matrix(np.asarray(D))``
            (or ``csr_matrix``): the same values, bit for bit, with the exact
            zeros (``+0`` and ``-0``) left out and the non-finite values
            (``nan``, ``inf``) kept as stored entries. A row scale (``s * D``)
            is applied. The indices are int32, or int64 when the rows or the
            stored entries exceed the int32 range. A structured design is
            never formed densely; a design made
            from a numeric matrix, or scaled by non-finite values, goes
            through its dense matrix.

        See Also
        --------
        to_formulaic : ``D.to_formulaic("sparse")``, the same CSC matrix as
            formulaic's ``ModelMatrix``, with the column dtypes and model spec.

        Notes
        -----
        A remote design (DuckDB tables, Parquet) raises ``NotImplementedError``:
        its rows stay in the database.

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> import XtX
        >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "f": ["a", "b", "c"]})
        >>> D = XtX.design_matrix("~ x + f", d)
        >>> S = D.to_sparse()
        >>> S.format, S.shape, S.nnz
        ('csc', (3, 4), 8)
        >>> np.array_equal(S.toarray(), np.asarray(D))
        True
        >>> (2 * D).to_sparse("csr").toarray()[1]
        array([2., 4., 2., 0.])
        """
        if format not in ("csc", "csr"):
            raise ValueError('`format` must be "csc" or "csr".')
        m = self._to_csc(np.dtype(np.float64))
        return m if format == "csc" else m.tocsr()

    def _to_csc(self, dtype: Any) -> Any:
        """The matrix as a SciPy CSC matrix, as ``scipy.sparse.csc_matrix()``
        gives it from the dense matrix, built from the rows' entries in
        O(n + nnz + p) (the row scale applied to the non-zero entries)."""
        import scipy.sparse

        s = self._scale
        # a non-finite scale turns exact zeros into nan (inf * 0)
        if self._dense is not None or not (s is None or _core.all_finite(s)):
            return scipy.sparse.csc_matrix(self.to_numpy(), dtype=dtype)
        # int64 indices beyond int32
        indptr, indices, data = _core.sparse(self.n, self.p, self._core_terms(), False, self._threads())
        if s is not None:
            data = s[indices] * data
        if data.dtype != dtype:
            data = data.astype(dtype)
        m = scipy.sparse.csc_matrix((data, indices, indptr), shape=(self.n, self.p))
        if s is not None:
            m.eliminate_zeros()  # zero scales, underflow
        return m

    def __repr__(self) -> str:
        kind = "structured" if self._structure is not None else "dense"
        kind += ", scaled" if self._scale is not None else ""
        cols = ", ".join(self.columns[:6]) + (", ..." if self.p > 6 else "")
        return f"<XtX.Design: {self.n} x {self.p} ({kind}): {cols}>"

    # ------------------------------------------------------------------
    # Products
    # ------------------------------------------------------------------

    def _can_fold_scale(self, operand=None, *, weights=None):
        """Only regroup products when all factors are in the core's safe range."""
        return (self.structured and _core.safe_scale(self._scale)
                and (weights is None or _core.safe_scale(weights))
                and (operand is None or _core.in_range(operand, 1e-100, 1e100)))

    def __matmul__(self, B: Any) -> np.ndarray:
        """X B: B a vector of p coefficients (gives n values) or a p x K matrix."""
        b = np.asarray(B, dtype=np.float64)
        vec = b.ndim == 1
        if vec:
            b = b.reshape(-1, 1)
        if b.ndim != 2 or b.shape[0] != self.p:
            raise ValueError(f"matmul: the design has {self.p} columns, the operand {b.shape[0]} rows.")
        if self._scale is not None and self._can_fold_scale(b):
            out = self._scale[:, None] * (self._unscaled() @ b)
        elif self._scale is None and self.structured and np.all(np.isfinite(b)):
            out = _ops.mult(self, np.asfortranarray(b))
        elif self._structure is not None:
            out = _rows.mult(self, b)
        else:
            out = np.empty((self.n, b.shape[1]))
            for i0, i1, X in _ops.dense_chunks(self):
                out[i0:i1] = X @ b
        return out[:, 0] if vec else out

    def __rmatmul__(self, A: Any) -> np.ndarray:
        """A X, A an m x n matrix (or n vector): (X' A')'."""
        a = np.asarray(A, dtype=np.float64)
        if a.ndim == 1:
            return self.T @ a
        return (self.T @ a.T).T

    @property
    def T(self) -> "Transposed":
        """The transposed design: ``D.T @ Y`` is X'Y without forming X."""
        return Transposed(self)

    def crossprod(self, other: Any = None, *, weights: Any = None, by: Any = None, groups: Any = None,
                  max_size: float = 1e8) -> np.ndarray:
        """X'X, or X' diag(weights) X with ``weights`` (one per row): p x p.

        R's ``crossprod(D, w)`` (X'w, p values) is ``D.T @ w`` here; R's
        ``crossprod(D, w * D)`` is ``D.crossprod(weights=w)``.

        Parameters
        ----------
        other
            None (X'X), or a second design on the same rows, in the same
            order: a :class:`Design` (another formula on the same data), a
            :class:`DesignCombination` or columns ``D2[:, j]``. Gives the
            ``p x q`` cross-Gram X' diag(weights) Y, from the row entries of
            the two designs, without forming either (``D.T @ D2`` is the
            same product). R: ``crossprod(X, w * Z)``.
        weights
            Optional row weights (one per row; any finite or non-finite
            values, with the dense product's NaN semantics).
        by
            None, or the groups: a :class:`Groups` made by
            :func:`design_groups` on this design, or one label per row
            (sorted labels, as :func:`design_statistic`). Then the Gram
            matrices X_g' diag(w_g) Y_g of every group, from one pass over
            the rows (a few large groups of one structured design,
            averaging 2,000 rows or more: the structured product of each
            group's rows), as an array of shape ``(G, p, q)`` (group ``g`` at
            ``out[g]``, in the order of ``by.levels``). Every group keeps
            all the columns: a group without a factor level has zeros in
            its rows and columns. R: ``crossprod(X, w * Z, by = g)``.
        groups
            With ``by``, the groups to compute: 0-based positions of the
            groups (rows of ``by.levels``), without repeats; the output
            then has ``len(groups)`` blocks in that order. A batch reads
            the same rows but accumulates only its groups, so that
            memory follows the batch.
        max_size
            With ``by``, the largest number of values (``G * p * q``) the
            result may hold (default 1e8, 800 MB): above it, an error
            gives the size; take the groups in batches with ``groups=``,
            or raise the limit.

        Examples
        --------
        >>> import numpy as np, pandas as pd, XtX
        >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
        >>> D = XtX.design_matrix("~ x", d)
        >>> D.crossprod(XtX.design_matrix("~ 0 + f", d))
        array([[2., 2.],
               [4., 6.]])
        >>> D.crossprod(by=d.f)[1]
        array([[ 2.,  6.],
               [ 6., 20.]])
        """
        if other is not None or by is not None or groups is not None:
            from ._algebra import crossprod

            return crossprod(self, other, weights=weights, by=by, groups=groups, max_size=max_size)
        w = _as_weights(weights, self.n)
        if self._scale is not None and self._can_fold_scale(weights=w):
            return self._unscaled().crossprod(weights=self._scale**2 * (1.0 if w is None else w))
        if self._scale is None and self.structured and (w is None or _core.all_finite(w)):
            return _ops.gram(self, w)
        if self._structure is not None:
            return _rows.gram(self, w)
        G = np.zeros((self.p, self.p))
        for i0, i1, X in _ops.dense_chunks(self):
            G += _dense_gram(X, None if w is None else w[i0:i1])
        return G

    def sum(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column sums (axis=0, weighted by `weights`) or row sums (axis=1)."""
        if _reduction_axis(axis, weights) == 1:
            return self @ np.ones(self.p)
        w = _as_weights(weights, self.n)
        if self._scale is not None:
            return self.T @ (np.ones(self.n) if w is None else w)
        if w is None:
            if self.structured:
                return _ops.xty(self, None)[:, 0]
            if self._structure is not None:
                return _rows.crossprod(self, np.ones((self.n, 1)))[:, 0]
            out = np.zeros(self.p)
            for _, _, X in _ops.dense_chunks(self):
                out += X.sum(axis=0)
            return out
        return self.T @ w

    def mean(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column means (axis=0, weighted by `weights`) or row means (axis=1)."""
        if _reduction_axis(axis, weights) == 1:
            return self.sum(axis=1) / self.p
        if weights is None:
            return self.sum() / self.n
        w = _as_weights(weights, self.n)
        return self.sum(weights=w) / w.sum()

    def with_data(self, data: Any, context: dict | None = None) -> "Design":
        """The same design on new data (levels, contrasts and the state of
        transforms such as ``poly()`` or ``center()`` are those of the
        original data)."""
        return design_matrix(self, data, context=context)

    def column(self, expr: str) -> np.ndarray:
        """An expression of the variables of the data, one value per row of the design (R's ``with(D, expr)``).

        ``expr`` is any Python expression whose names are the columns of the data the design was built from (numpy
        arrays of the rows the design kept, after ``na_action`` dropped rows), ``np``, the names of the
        design's ``context``, and ``log`` (natural), ``exp``, ``sqrt`` and ``I`` as in a formula, so that an
        expression means the same on a remote design.  The result is a float64 vector that lines up with the rows of ``np.asarray(D)``
        (and of ``D[i]``: the expression is evaluated over the rows ``i``, as R's ``with(D[i, ], expr)``, so an
        aggregate such as ``x.mean()`` is over those rows), as in ``y - D @ b``.  A bare column name gives that column.  A row scale (``s * D``) is ignored, as R's
        ``with()`` reads the variables, not the matrix.

        The design keeps a reference to its data (no copy), so the data is not freed while the design lives.
        A design made from a numeric matrix has no data and raises an error.

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> import XtX
        >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, np.nan, 3.0, 5.0]})
        >>> D = XtX.design_matrix("y ~ x", d)
        >>> D.column("y - 2 * x")
        array([-1., -2., -7.])
        """
        if not isinstance(expr, str):
            raise TypeError("`expr` must be a string: an expression of the variables of the data.")
        if self._src is None:
            if self._structure is None and self._dense is not None and self.model_spec is None:
                raise ValueError("This design has no data (built from a matrix): use the vectors themselves.")
            raise ValueError("This design has no data to evaluate `expr` on: the rows it kept in the data could "
                             "not be found (a design with a term that formulaic builds densely).")
        data, kept, sel, context = self._src
        return _evaluate_column(expr, data, kept if sel is None else kept[sel], context)

    # ------------------------------------------------------------------
    # Rows: selection and scaling (R: `D[i, ]` and `s * D`)
    # ------------------------------------------------------------------

    def _unscaled(self) -> "Design":
        """The same design without its row scale (sharing the structure and
        the caches, which do not depend on the scale)."""
        out = object.__new__(Design)
        out.__dict__.update(self.__dict__)
        out._scale = None
        return out

    def __getitem__(self, i: Any) -> Any:
        """Select rows, as numpy does: ``D[i]`` is the design of the rows
        ``i`` of the matrix, and ``np.asarray(D[i])`` equals ``np.asarray(D)[i]``
        exactly. ``i`` is a slice, an integer, or an array or list of integers
        (0-based, negative ones counting from the end, repeats allowed) or of
        booleans (one per row). The result always has two dimensions (a single
        integer gives a one-row design, as ``D[[i]]``). The columns are those
        of ``D``; the variables are subset, never the dense matrix. A row scale
        is kept for the selected rows. R's ``D[i, ]`` is the same with 1-based
        positions, where negative ones drop rows.

        ``D[:, j]`` and ``D[i, j]`` select columns, without forming the
        matrix: a :class:`DesignColumns` (``D[:, :]`` is ``D[:]``, rows). ``j``
        is an integer, a column name, a slice, a list or array of integers
        or names, or a boolean mask (one per column); the columns keep the
        requested order and a repeated column is repeated. A single ``j``
        keeps two dimensions (one column), as a single row does. Rows and
        columns are selected one after the other (``D[i, j]`` is
        ``D[i][:, j]``); two arrays (lists or masks) at once raise an
        ``IndexError``, being neither numpy's paired selection nor a
        Cartesian one by convention: write ``D[i][:, j]`` for the rows ``i``
        of the columns ``j``.

        Examples
        --------
        >>> import pandas as pd, numpy as np, XtX
        >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "f": ["a", "b", "c"]})
        >>> D = XtX.design_matrix("~ x + f", d)
        >>> D[:, ["x", "Intercept"]].columns
        ['x', 'Intercept']
        >>> np.asarray(D[1:, 1])
        array([[2.],
               [3.]])
        """
        if isinstance(i, tuple):
            if len(i) != 2:
                raise TypeError("A design has two dimensions: select with `D[i]`, `D[:, j]` or `D[i, j]`.")
            i, j = i
            if not (isinstance(j, slice) and j == slice(None)):
                from ._algebra import _select

                return _select(self, i, j)
        if i is Ellipsis:
            i = slice(None)
        rows = _row_positions(i, self.n)
        out = self._rows(rows)
        if self._scale is not None:
            out._scale = np.ascontiguousarray(self._scale[rows])
        return out

    def _rows(self, rows: np.ndarray) -> "Design":
        """The unscaled design of the rows ``rows`` (valid positions)."""
        base = self._unscaled()
        index = base.index
        if index is not None and hasattr(index, "take"):
            index = index.take(rows)
        elif index is not None:
            index = None
        src = base._src
        if src is not None:
            src = (src[0], src[1], rows if src[2] is None else src[2][rows], src[3])
        if base._structure is None:
            out = Design(dense=np.asfortranarray(base._dense[rows]), names=base.columns, spec=base.model_spec,
                         index=index, dtypes=base._dtypes, backend=base._backend)
            out._shared = False  # (a copy)
            out._src = src
            return out
        S = base._structure
        terms = []
        # Formulaic can encode the same variable separately in several terms.
        codes, values = {}, {}
        for t in S.terms:
            comps = []
            for c in t.components:
                if c.kind == "f":
                    if c.var not in codes:
                        codes[c.var] = np.ascontiguousarray(c.codes[rows])
                    comps.append(replace(c, codes=codes[c.var]))
                else:
                    key = (c.var, tuple(c.names))
                    if key not in values:
                        values[key] = np.asfortranarray(c.values[rows])
                    comps.append(replace(c, values=values[key]))
            terms.append(replace(t, components=comps))
        out = Design(structure=replace(S, terms=terms, n=len(rows), index=index))
        out._src = src
        return out

    def _scaled(self, s: Any) -> "Design":
        if isinstance(s, Design) or hasattr(s, "_quad"):
            raise ValueError("`*` and `/` between two designs are not supported.")
        a = np.asarray(s.to_numpy() if hasattr(s, "to_numpy") else s)
        if a.dtype.kind not in "biuf" or a.ndim > 1 or a.size not in (1, self.n):
            raise ValueError(f"A design can only be scaled by a number or a numeric vector of length {self.n} "
                             "(one value per row).")
        a = a.astype(np.float64).reshape(-1)
        if a.size == 1:
            a = np.full(self.n, a[0])
        out = self._unscaled()
        out._scale = np.ascontiguousarray(a if self._scale is None else self._scale * a)
        return out

    def __mul__(self, s: Any) -> "Design":
        """``D * s`` (and ``s * D``): scale row i by ``s[i]``, ``s`` a number
        or one value per row. Every product (``D @ B``, ``D.T @ Y``,
        ``crossprod``, sums, ...) is that of the scaled matrix, computed
        without forming it; scales multiply, and survive ``D[i]``."""
        return self._scaled(s)

    __rmul__ = __mul__

    def __truediv__(self, s: Any) -> "Design":
        """``D / s``: scale row i by ``1 / s[i]``."""
        if isinstance(s, Design) or hasattr(s, "_quad"):
            raise ValueError("`*` and `/` between two designs are not supported.")
        a = np.asarray(s.to_numpy() if hasattr(s, "to_numpy") else s, dtype=np.float64)
        return self._scaled(1.0 / a)

    def __neg__(self) -> "Design":
        return self._scaled(-1.0)

    def __pos__(self) -> "Design":
        return self

    # ------------------------------------------------------------------
    # Combinations and columns (R: `D1 - D0`, `D[, j]`)
    # ------------------------------------------------------------------

    def __add__(self, other: Any) -> Any:
        """``D1 + D0`` and ``D1 - D0``: a :class:`DesignCombination` of two
        designs (scaled or not) with the same columns, model spec and rows,
        whose products are computed without forming either matrix. Adding a
        number or an array is not supported."""
        from ._algebra import add

        return add(self, other, 1)

    def __radd__(self, other: Any) -> Any:
        from ._algebra import add

        return add(other, self, 1)

    def __sub__(self, other: Any) -> Any:
        from ._algebra import add

        return add(self, other, -1)

    def __rsub__(self, other: Any) -> Any:
        from ._algebra import add

        return add(other, self, -1)

    def _columns(self, cols: np.ndarray) -> Any:
        from ._algebra import _subset

        return _subset(self, cols)


class Transposed:
    """X' of a design: ``D.T @ Y``."""

    __array_priority__ = 100

    def __init__(self, design: Design):
        self.design = design

    @property
    def shape(self) -> tuple[int, int]:
        return (self.design.p, self.design.n)

    @property
    def T(self) -> Design:
        return self.design

    def __matmul__(self, Y: Any) -> np.ndarray:
        D = self.design
        if Y is D:
            return D.crossprod()
        from ._algebra import _in_memory

        if _in_memory(Y):  # (X'Y of two designs: without forming Y)
            return D.crossprod(Y)
        y, vec = _as_float_matrix(Y, D.n, "Y")
        if D._scale is not None and D._can_fold_scale(y):
            out = D._unscaled().T @ np.asfortranarray(D._scale[:, None] * y)
            return out[:, 0] if vec else out
        if D._scale is None and D.structured and _core.all_finite(y):
            out = _ops.xty(D, y)
        elif D._structure is not None:
            out = _rows.crossprod(D, y)
        else:
            out = np.zeros((D.p, y.shape[1]))
            for i0, i1, X in _ops.dense_chunks(D):
                out += X.T @ y[i0:i1]
        return out[:, 0] if vec else out

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return self.design.__array__(dtype=dtype, copy=copy).T


# ----------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------


class _Variables(dict):
    """The data's columns for ``eval``, read on first use (and only the ones the expression names), on the rows
    `kept`."""

    def __init__(self, data: Any, kept: np.ndarray):
        super().__init__()
        self._data, self._kept = data, kept

    def __missing__(self, name: str) -> Any:
        try:
            v = _data_column(self._data, name)
        except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            raise KeyError(name) from None
        v = v[self._kept]
        self[name] = v
        return v


def _data_column(data: Any, name: str) -> np.ndarray:
    """A column of the data as a numpy array (pandas, polars through narwhals, or a dict of arrays)."""
    if isinstance(data, pd.DataFrame):
        s = data[name]
        if isinstance(s, pd.DataFrame):
            raise KeyError(name)
        if getattr(s.dtype, "numpy_dtype", None) is not None and s.dtype.kind in "biuf":  # (nullable: NaN)
            return s.to_numpy(dtype=np.float64, na_value=np.nan)
        return s.to_numpy()
    if isinstance(data, dict):
        return np.asarray(data[name])
    import narwhals as nw

    return nw.from_native(data, eager_only=True).get_column(name).to_numpy()


def _evaluate_column(expr: str, data: Any, kept: np.ndarray, context: dict | None) -> np.ndarray:
    # (the functions of the formula language that the remote translation also reads: log is the natural log)
    scope = {"log": np.log, "exp": np.exp, "sqrt": np.sqrt, "I": lambda x: x}
    scope.update(context or {})
    scope["np"] = np
    vars_ = _Variables(data, kept)
    try:
        res = eval(expr, scope, vars_)
    except NameError as e:
        raise ValueError(f"`{expr}`: {e} (the variables of the data, `np` and the design's context are the "
                         "names an expression can use).") from None
    if isinstance(res, (pd.Series, pd.Index)):
        res = res.to_numpy()
    res = np.asarray(res)
    n = len(kept)
    if res.dtype.kind not in "biuf":
        raise TypeError(f"`{expr}` is not numeric (its values are {res.dtype}): `column()` returns a float64 vector.")
    if res.shape != (n,):
        raise ValueError(f"`{expr}` must give one value per row ({n} rows), not an array of shape {res.shape}.")
    return res.astype(np.float64)


def design_matrix(formula: Any, data: Any = None, *, context: dict | None = None,
                  na_action: str = "drop", ensure_full_rank: bool = True,
                  table: str | None = None, compress: Any = "auto") -> Design:
    """Build a design matrix without forming it.

    Parameters
    ----------
    formula
        A formula, as accepted by formulaic (``"y ~ x * g"``: the response,
        if any, is ignored), a ``formulaic.ModelSpec``, or an earlier
        :class:`Design`, to build the same design on new data (levels,
        contrasts and transform state are then those of the first data).
        A 2-d numeric array is wrapped as a dense design.
    data
        A pandas or polars data frame, or anything formulaic accepts.
        Or a DuckDB connection (with `table`), or the path of
        Parquet files (a string, globs allowed, or a list of them, as in R):
        the rows then stay in the database and the result is a
        :class:`RemoteDesign`; see below.  Parquet paths open a private
        in-memory DuckDB connection that reads the files with
        ``read_parquet()``; it is closed when the design is garbage
        collected (`table` is then refused).
    context
        Extra names for the formula's expressions.
    na_action, ensure_full_rank
        As in ``formulaic.model_matrix()``.

    table
        With a DuckDB connection as `data`: the name of the table or view
        that holds the rows, quoted as one identifier.  For the rows of a
        query, make a view of it, a temporary one for instance (which a
        read-only database allows), and give its name:
        ``con.execute("CREATE TEMP VIEW v AS SELECT ...")``, then
        ``design_matrix(formula, con, table="v")``.  Trusted
        input: formulas are Python code (formulaic evaluates them in memory;
        remotely they are translated to SQL, never evaluated), and the SQL
        expressions that remote designs take are run with the rights
        of the connection; pass them only from sources you trust.  Column
        names are always quoted, whatever characters they hold (backticks in
        a formula: ``"y ~ `my col`"``).
    compress
        For a remote design: whether its products are computed from the distinct rows of the design (cells of
        the factors' levels and the values of the numeric variables) instead of the rows.  ``"auto"`` (the
        default, R's ``xtx.remote_compress``) compresses ``crossprod()`` and ``D.T @ y`` when the design has at
        least 8 numeric columns and an estimate says that there are few distinct rows (at most 1% of the
        rows, and at most ``XtX._remote_compress.OPTIONS["max"]``, 1e6); column sums are not compressed.
        ``True`` (``"always"``) compresses unless every row is distinct, ``False`` (``"never"``) never.  The
        products are the same either way, up to rounding.  The mode is also the attribute ``D.compress``.

    Returns
    -------
    Design
        Its matrix, ``np.asarray(D)``, is identical bit for bit to
        ``formulaic.model_matrix(formula, data).rhs``, with the same column
        names (``D.columns``), except in one deliberate way: XtX computes in
        float64, and converts numeric variables to float64 before it
        multiplies them in an interaction (``a:b``).  formulaic multiplies in
        the variables' own dtypes, so interactions of narrow integer
        (``int8``, ``uint8``, ``int16``, ...) or ``float32`` columns can
        differ: ``int8`` 100 times 100 is 10000 here (formulaic wraps around
        to 16), and ``float32`` 100 times 1.23 is 123.00000190734863 here
        (123.0 in formulaic).  Products, conversions (:meth:`Design.to_formulaic`,
        :meth:`Design.to_sparse`), subsets and designs of new data all use
        this float64 matrix.  Expressions in the formula (``I(a * b)``,
        transforms) are evaluated by formulaic, in the data's dtypes.  A
        design with a term scaled by a constant (``a:2``) is formulaic's own
        matrix, built from the numeric variables converted to float64 (so its
        columns are float64).  With a DuckDB connection, a
        :class:`~XtX._remote.RemoteDesign`: ``crossprod()``, ``D.T @ y`` and
        column sums, computed by the database (see its documentation for
        what is supported).

    Examples
    --------
    >>> import duckdb, pandas as pd, numpy as np
    >>> import XtX
    >>> con = duckdb.connect()
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0], "f": list("abab")})
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> D = XtX.design_matrix("y ~ x + f", con, table="d")
    >>> D.columns
    ['Intercept', 'x', 'f[T.b]']
    >>> np.allclose(D.crossprod(), XtX.design_matrix("y ~ x + f", d).crossprod())
    True
    """
    from ._remote import is_connection
    from ._remote_source import is_parquet_source

    if is_parquet_source(data):
        from ._remote_source import parquet_design

        return parquet_design(formula, data, table=table, na_action=na_action,
                              ensure_full_rank=ensure_full_rank, compress=compress)
    if is_connection(data):
        from ._remote import remote_design

        return remote_design(formula, data, table=table, na_action=na_action,
                             ensure_full_rank=ensure_full_rank, compress=compress)
    if table is not None:
        raise ValueError("`table` needs a DuckDB connection as `data`.")
    if data is None:
        X = np.asarray(formula, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("`formula` must be a formula, a design, or a numeric matrix.")
        names = list(formula.columns) if hasattr(formula, "columns") else None
        D = Design(dense=np.asfortranarray(X), names=names)
        # no copy was made: the caller's array, or a view of its data
        D._shared = D._dense is X and not isinstance(formula, (list, tuple)) and (
            not isinstance(formula, np.ndarray) or np.may_share_memory(X, formula))
        return D
    spec_overrides: dict[str, Any] = {}
    if isinstance(formula, Design):
        if formula.model_spec is None:
            raise ValueError("this design has no formula to apply to new data.")
        formula = formula.model_spec
    else:
        spec_overrides = {"na_action": na_action, "ensure_full_rank": ensure_full_rank}
    S = F.build(formula, data, context=context, **spec_overrides)
    if S is not None:
        D = Design(structure=S)
        # scan the variables now, as the R package does: the kernels the
        # products use are known when the design is built
        D.structured
        return D
    # a term the structure does not describe: formulaic's dense matrix
    mm = F.dense(formula, data, context=context, **spec_overrides)
    if hasattr(mm, "rhs"):
        mm = mm.rhs
    D = Design(dense=np.asfortranarray(np.asarray(mm.to_numpy(), dtype=np.float64)), names=list(mm.columns),
               spec=mm.model_spec, index=getattr(mm, "index", None),
               dtypes=_frame_dtypes(mm.__wrapped__), backend=F.narwhals_backend(data))
    D._shared = False  # (formulaic's matrix, built from the data)
    # the rows formulaic kept, for D.column()
    kept = F.kept_rows(formula, data, context, **spec_overrides)
    if kept is not None and len(kept) == D.n:
        D._src = (data, kept, None, context)
    return D


def _frame_dtypes(m: Any) -> list[np.dtype] | None:
    """The numpy dtypes of the columns of a data frame (pandas or another
    type narwhals knows), or None for a matrix."""
    if isinstance(m, pd.DataFrame):
        return [np.dtype(dt) for dt in m.dtypes]
    if hasattr(m, "schema"):
        try:
            import narwhals as nw

            return [np.dtype(dt) for dt in nw.from_native(m, eager_only=True).to_pandas().dtypes]
        except Exception:
            return None
    return None


def _is_symmetric(V: np.ndarray) -> bool:
    return bool(np.array_equal(V, V.T))


def quadratic_diagonal(x: Any, V: Any) -> np.ndarray:
    """diag(X V X'), the quadratic form of each row: ``((X @ V) * X).sum(1)``.

    For the variance of predictions, ``V`` the covariance of the
    coefficients. Computed from the factor codes and numeric columns, with
    small tables of V and the contrasts, without forming X.
    """
    if hasattr(x, "_remote_quad"):  # (a remote design: a lazy column)
        return x._remote_quad(V)
    V = np.asarray(V, dtype=np.float64)
    if hasattr(x, "_quad"):  # (a combination of designs or a column subset)
        if V.shape != (x.p, x.p):
            raise ValueError(f"`V` must be {x.p} x {x.p}.")
        if not np.all(np.isfinite(V)):
            raise ValueError("`V` must be finite.")
        return x._quad(V)
    if not isinstance(x, Design):
        X = np.asarray(x, dtype=np.float64)
        return np.sum((X @ V) * X, axis=1)
    if V.shape != (x.p, x.p):
        raise ValueError(f"`V` must be {x.p} x {x.p}.")
    if not np.all(np.isfinite(V)):
        raise ValueError("`V` must be finite.")
    if x._scale is not None and x._can_fold_scale(V):
        return x._scale**2 * quadratic_diagonal(x._unscaled(), V)
    # R's rule (xtx_quad in primitives.R): the tables, unless the design is
    # wide and sparse and V symmetric (the row kernel is then faster, and
    # keeps the cancellation of a non-symmetric V in the tables).
    # The tables also need V within the range where their sums cannot
    # overflow, and give way to the row kernel when they return non-finite
    # values.
    if (x._scale is None and x.structured and not (_ops.quad_sparse_rows(x) and _is_symmetric(V))
            and _core.in_range(V, 1e-100, 1e100)):
        out = _ops.quad(x, V)
        if out is not None and _core.all_finite(out):
            return out
    if x._structure is not None:
        return _rows.quad(x, V)
    out = np.empty(x.n)
    for i0, i1, X in _ops.dense_chunks(x):
        out[i0:i1] = np.sum((X @ V) * X, axis=1)
    return out


def augmented_gram(x: Design, z: Any, *, weights: Any = None, centered: bool = True) -> dict[str, Any]:
    """The Gram of the augmented design ``[X z]``: the moments of a least squares problem.

    Returns a dict with ``xtx`` (X'WX), ``xty`` (X'Wz), ``yty`` (z'Wz) and,
    with ``centered``, ``tss`` (the weighted sum of squares of z around its
    weighted mean, computed in a second pass around that mean).

    On a remote design (see :func:`design_matrix`) the database computes them:
    ``z`` and ``weights`` are a column or a SQL expression of the table (a string),
    one scan gives the moments and a second the total sum of squares.  The
    dict also has ``n`` (the rows used), ``sumw`` and, with ``centered``,
    ``sumy``, as in R.

    Examples
    --------
    >>> import duckdb, pandas as pd, numpy as np, XtX
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0], "w": [1.0, 2.0, 1.0, 2.0]})
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> R = XtX.design_matrix("y ~ x", con, table="d")
    >>> m = XtX.augmented_gram(R, "y", weights="w")
    >>> m2 = XtX.augmented_gram(XtX.design_matrix("y ~ x", d), d["y"].to_numpy(), weights=d["w"].to_numpy())
    >>> bool(np.allclose(m["tss"], m2["tss"]) and np.allclose(m["xtx"], m2["xtx"]))
    True
    """
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    if isinstance(x, RemoteScaled):
        raise NotImplementedError("augmented_gram() is not available on a scaled remote design; use crossprod(), "
                                  "`.T @` and weights= of the unscaled design.")
    if isinstance(x, RemoteDesign):
        from ._remote_source import remote_moments

        return remote_moments(x, z, weights, centered)
    if not isinstance(x, Design):
        x = design_matrix(x)
    zc, _ = _as_float_matrix(z, x.n, "z")
    if zc.shape[1] != 1:
        raise ValueError("`z` must be one column.")
    w = _as_weights(weights, x.n)
    # yty and tss come from the core's loop, which R runs too (bitwise equal)
    mom = _core.moments(zc[:, 0], w)
    if x._scale is not None and x._can_fold_scale(zc, weights=w):
        # X'WX and X'Wz of the scaled matrix: weights s^2 w, and z scaled by 1/s
        # is avoided (s may be 0) by using X'(s w z) directly
        sw = x._scale**2 * (1.0 if w is None else w)
        out = {"xtx": x._unscaled().crossprod(weights=sw),
               "xty": x._unscaled().T @ (x._scale * (1.0 if w is None else w) * zc[:, 0]),
               "yty": mom[0]}
        if centered:
            out["tss"] = mom[3]
        return out
    if x._scale is None and x.structured and _core.all_finite(zc) and (w is None or _core.all_finite(w)):
        G = _ops.gram(x, w, zc)
    elif x._structure is not None:
        z = zc[:, 0]
        xty = _rows.crossprod(x, zc)[:, 0] if w is None else _rows.response(x, w, z)
        G = np.empty((x.p + 1, x.p + 1))
        G[:x.p, :x.p] = _rows.gram(x, w)
        G[:x.p, x.p] = G[x.p, :x.p] = xty
        G[x.p, x.p] = mom[0]
    else:
        G = np.zeros((x.p + 1, x.p + 1))
        for i0, i1, X in _ops.dense_chunks(x):
            A = np.column_stack([X, zc[i0:i1]])
            G += _dense_gram(A, None if w is None else w[i0:i1])
    p = x.p
    out = {"xtx": G[:p, :p], "xty": G[:p, p], "yty": mom[0]}
    if centered:
        out["tss"] = mom[3]
    return out


def design_statistic(x: Design, stat: str = "sum", by: Any = None, *, weights: Any = None) -> Any:
    """The sum or mean of each column, over all rows or within groups.

    Parameters
    ----------
    stat
        ``"sum"`` or ``"mean"``.
    by
        None, or one group label per row (an array, a pandas Series, a
        polars Series): then one row of results per group, the groups in
        sorted order. Or a :class:`Groups` made by :func:`design_groups`
        on this design (rows in the order of its levels). For a remote
        design: a column of the table, a SQL expression (a string), a
        column of the design, or a :class:`RemoteGroups` made by
        :func:`design_groups` on this design.
    weights
        Optional row weights w: ``"sum"`` is sum(w x) and ``"mean"`` is
        sum(w x) / sum(w).

    Returns
    -------
    A pandas Series (``by=None``) or DataFrame (one row per group), named
    by the design's columns.
    """
    if stat not in ("sum", "mean"):
        raise ValueError('`stat` must be "sum" or "mean".')
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    if isinstance(x, (RemoteDesign, RemoteScaled)):
        from ._remote_columns import RemoteColumn
        from ._remote_groups import RemoteGroups

        if isinstance(by, RemoteGroups) and isinstance(x, RemoteDesign):
            return pd.DataFrame(by._statistic(x, stat, weights), columns=x.columns, index=by._index)
        if isinstance(by, RemoteGroups):  # (a scaled design: its own error, groups of it are not supported)
            return x._statistic(stat, by, weights)
        if by is not None and not isinstance(by, (str, RemoteColumn)):
            raise TypeError("For a remote design `by` is a column of the table, a SQL expression (a string) or a "
                            "column of the design.")
        return x._statistic(stat, by, weights)
    if not isinstance(x, Design) and not hasattr(x, "_group_sums"):
        x = design_matrix(x)
    wv = _as_weights(weights, x.n)
    if by is None:
        s = x.sum(weights=wv)
        if stat == "mean":
            s = s / (x.n if wv is None else wv.sum())
        return pd.Series(s, index=x.columns)
    from ._groups import Groups

    from ._remote_groups import RemoteGroups

    if isinstance(by, RemoteGroups):
        raise TypeError("`by` is a grouping of a remote design, and `x` is an in-memory design.")
    if isinstance(by, Groups):
        by._check_design(x)
        codes, G, index = by._sum_codes(), by.G, by._index()
    else:
        if hasattr(by, "to_numpy"):
            by = by.to_numpy()
        by = np.asarray(by)
        if by.shape[0] != x.n:
            raise ValueError(f"`by` must have one value per row of the design ({x.n}).")
        codes, uniques = pd.factorize(by, sort=True, use_na_sentinel=True)
        if np.any(codes < 0):
            raise ValueError("`by` has missing values.")
        G = len(uniques)
        codes = np.ascontiguousarray(codes.astype(np.int32) + 1)
        index = pd.Index(uniques, name="by")
    S = _group_sums(x, codes, G, wv)
    if stat == "mean":
        tot = np.bincount(codes - 1, weights=wv, minlength=G)
        with np.errstate(invalid="ignore", divide="ignore"):
            S = S / tot[:, None]
    return pd.DataFrame(S, columns=x.columns, index=index)


def _group_sums(x: Design, codes: np.ndarray, G: int, wv: np.ndarray | None) -> np.ndarray:
    """Sums of the rows of a design within groups (G x p): `codes` 1..G, one
    per row; `wv` optional weights, which multiply the row scale of `x`."""
    if not isinstance(x, Design):  # (a combination of designs or a column subset)
        return x._group_sums(codes, G, wv)
    if x._scale is not None and x._can_fold_scale(wv):
        wv = x._scale * (1.0 if wv is None else wv)
        x = x._unscaled()
    if x._scale is None and x.structured and (wv is None or _core.all_finite(wv)):
        return _ops.gsum(x, codes, G, wv)
    if x._structure is not None:
        W = np.ones((x.n, 1)) if wv is None else wv.reshape(-1, 1)
        return _rows.crossprod(x, W, codes, G).T
    S = np.zeros((G, x.p))
    for i0, i1, X in _ops.dense_chunks(x):
        Xw = X if wv is None else X * wv[i0:i1, None]
        np.add.at(S, codes[i0:i1] - 1, Xw)
    return S


def design_finite(x: Design) -> bool:
    """Are all entries of the design finite? Checked from the variables
    (without forming the matrix) when they are finite and far from
    overflow; exactly otherwise."""
    from ._remote import _RemoteRows

    if isinstance(x, _RemoteRows):
        raise NotImplementedError("design_finite() is not available on a remote design, whose rows stay in the "
                                  "database (rows with a missing variable are left out).")
    if hasattr(x, "_finite"):  # (a combination of designs or a column subset)
        return bool(np.all(x._finite()))
    if not isinstance(x, Design):
        return bool(np.all(np.isfinite(np.asarray(x, dtype=np.float64))))
    if x.n == 0 or x.p == 0:
        return True
    if x._scale is not None:
        # exact: the scaled entries, a block of rows at a time
        return all(bool(np.all(np.isfinite(X))) for _, _, X in _ops.dense_chunks(x))
    if x.structured:
        return True
    if x._structure is not None:
        return bool(np.all(_rows.finite(x)))
    for _, _, X in _ops.dense_chunks(x):
        if not np.all(np.isfinite(X)):
            return False
    return True
