"""The design matrix object and the public functions."""

from __future__ import annotations

from functools import cached_property
from typing import Any
from uuid import uuid4

import numpy as np

from . import _core, _ops, _rows
from ._numpy import MatrixProtocol, TransposedMatrix, as_row_scale, floats, length_error, unwrap
from ._optional import F, pd
from ._options import n_threads
from ._structure import Structure, _byte_backed, _immutable


def _vector(v: Any, n: int, what: str) -> np.ndarray:
    """v as n finite doubles."""
    a = np.ascontiguousarray(floats(v, f"`{what}`"))
    if a.shape != (n,):
        raise ValueError(f"`{what}` must be a numeric vector of length {n}, not an array of shape {a.shape}.")
    if not _core.all_finite(a):
        raise ValueError(f"`{what}` must be finite.")
    return a


def _as_float_matrix(y: Any, n: int, what: str) -> tuple[np.ndarray, bool]:
    """y as an n x K float64 Fortran matrix, and whether it was a vector."""
    a = floats(y, f"`{what}`")
    if a.ndim not in (1, 2) or a.shape[0] != n:
        raise length_error(f"`{what}` must have one row", n, a)
    vec = a.ndim == 1
    return np.asfortranarray(a[:, None] if vec else a), vec


def _as_coefficients(B: Any, p: int) -> tuple[np.ndarray, bool]:
    """B as a p x K float64 matrix, and whether it was a vector."""
    b = floats(B)
    if b.ndim not in (1, 2) or b.shape[0] != p:
        raise ValueError(f"matmul: the design has {p} columns, and the operand has shape {b.shape}.")
    return b[:, None] if b.ndim == 1 else b, b.ndim == 1


# Keep the common single scale as a contiguous vector. A tuple records
# successive multiplications of each entry, in user order. A scalar needs
# just one element, including on row gathers.
_Scale = np.ndarray | tuple[np.ndarray, ...] | None


def _scales(scale: _Scale) -> tuple[np.ndarray, ...]:
    return () if scale is None else scale if isinstance(scale, tuple) else (scale,)


def _append_scale(scale: _Scale, value: np.ndarray) -> _Scale:
    return value if scale is None else (*_scales(scale), value)


def _map_scales(scale: _Scale, transform) -> _Scale:
    if isinstance(scale, tuple):
        return tuple(map(transform, scale))
    return None if scale is None else transform(scale)


def _take_scales(scale: _Scale, rows: np.ndarray) -> _Scale:
    return _map_scales(scale, lambda v: v if v.size == 1 else v[rows])


def _scale_entries(out: np.ndarray, scale: _Scale, rows=slice(None)) -> np.ndarray:
    """Apply each scale in place to a private block or sparse entries."""
    for s in _scales(scale):
        if s.size == 1:
            out *= s[0]
        else:
            out *= s[rows, None] if out.ndim == 2 else s[rows]
    return out


def _check_labels(x, values):
    """Check known observation labels before conversion discards them."""
    index = getattr(values, "index", None)
    if index is not None and not callable(index) and len(index) == x.n:
        from ._groups import _check_orders, _row_orders

        _check_orders(_row_orders(x) + _row_orders(values), x.n)
        return index
    return None


def _as_weights(w: Any, n: int, x=None) -> np.ndarray | None:
    if w is None:
        return None
    if x is not None:
        _check_labels(x, w)
    a = np.ascontiguousarray(as_row_scale(w, n, "`weights`"))
    if a.shape != (n,):
        raise length_error("`weights` must have one value", n, a)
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


class _LocalMatrix(MatrixProtocol):
    """Operations common to a design, a combination and a column subset."""

    n: int
    p: int

    @cached_property
    def index(self):
        # Only unlabelled, ungathered blocks leave index unset. Explicit
        # None (e.g. a plain matrix) and supplied labels shadow this default.
        return vars(self).setdefault("_positions", _immutable(np.arange(self.n)))

    def __getstate__(self):
        state = vars(self).copy()
        # A displayed 0..n-1 index is reproducible. Keep actual gathers
        # and any index the caller supplied, even if its values are 0..n-1.
        if state.get("_row_selection") is None:
            positions = state.pop("_positions", None)
            if positions is not None and state.get("index") is positions:
                del state["index"]
        return state

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.p)

    def __len__(self) -> int:
        return self.n

    @property
    def T(self) -> "Transposed":
        """The transposed design: ``D.T @ Y`` is X'Y without forming X."""
        return Transposed(self)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if copy is False:
            raise ValueError("Cannot convert this design without a copy")
        X = self.to_numpy()
        return X if dtype is None else X.astype(dtype, copy=False)

    def __matmul__(self, B: Any) -> np.ndarray:
        """X B: B a vector of p coefficients (gives n values) or a p x K matrix."""
        b, vec = _as_coefficients(B, self.p)
        return self._product(b, vec, transpose=False)

    def _product(self, b, vec, *, transpose):
        """Kernels take matrices. A vector input alone drops the final axis."""
        if isinstance(self, Design):
            out = _ops.product(self, "transpose" if transpose else "project", b, vec)
            if out is not None:
                return out
        else:
            b = np.asfortranarray(b)
        out = self._tmatmul(b) if transpose else self._matmul(b)
        return out[:, 0] if vec else out

    def crossprod(self, other: Any = None, *, weights: Any = None, by: Any = None, groups: Any = None,
                  max_size: float = float(_core.GROUP_MAX)) -> np.ndarray:
        """X'X, or X' diag(weights) X with ``weights`` (one per row): p x p.

        R's ``crossprod(D, w)`` (X'w, p values) is ``D.T @ w`` here; R's
        ``crossprod(D, weights = w)`` is ``D.crossprod(weights=w)``.

        On a combination, this includes both cross terms. On a subset,
        XtX can compute only the selected columns of the product.

        Parameters
        ----------
        other
            None (X'X), or a second design on the same rows, in the same
            order: a :class:`Design` (another formula on the same data), a
            :class:`DesignCombination` or columns ``D2[:, j]``. Gives the
            ``p x q`` cross-Gram X' diag(weights) Y, from the row entries of
            the two designs, without forming either (``D.T @ D2`` is the
            same product). R: ``crossprod(X, Z, weights = w)``.
        weights
            Optional row weights (one per row; any finite or non-finite
            values, with the dense product's NaN semantics).
        by
            None, or the groups: a :class:`Groups` made by
            :func:`design_groups` on this design, or the name of a variable
            of the data or one label per row
            (sorted labels, as :func:`design_statistic`). Then the Gram
            matrices X_g' diag(w_g) Y_g of every group as an array of
            shape ``(G, p, q)`` (group ``g`` at
            ``out[g]``, in the order of ``by.levels``). Every group keeps
            all the columns: a group without a factor level has zeros in
            its rows and columns. R: ``crossprod(X, Z, weights = w, by = g)``.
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
        >>> from formulaic import model_matrix
        >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "f": ["a", "b", "a", "b"]})
        >>> D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
        >>> D.crossprod(model_matrix("~ 0 + f", d, materializer=XtX.FormulaicMaterializer))
        array([[2., 2.],
               [4., 6.]])
        >>> D.crossprod(by=d.f)[1]
        array([[ 2.,  6.],
               [ 6., 20.]])
        """
        from ._algebra import crossprod

        return crossprod(self, other, weights, by, groups, max_size)

    def sum(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column sums (axis=0) or row sums (axis=1).

        ``D.sum(weights=w)`` computes a checked dot product of each column
        with ``w``. In ``(w * D).sum()``, each product rounds before summation.
        For sums by group, see :func:`design_statistic`.
        """
        if _reduction_axis(axis, weights) == 1:
            return self @ np.ones(self.p)
        return _rows.totals(self, weights=_as_weights(weights, self.n, self))

    def mean(self, axis: int = 0, *, weights: Any = None) -> np.ndarray:
        """Column means (axis=0) or row means (axis=1).

        ``D.mean(weights=w)`` divides each checked dot product by the sum
        of the weights. ``(w * D).mean()`` averages the rounded products
        over all rows. For means by group, see :func:`design_statistic`.
        """
        axis = _reduction_axis(axis, weights)
        if weights is None:
            return _rows.mean(self, rows=axis == 1)
        w = _as_weights(weights, self.n, self)
        return _rows.totals(self, weights=w) / _rows.totals(w)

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
        >>> from formulaic import model_matrix
        >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "f": ["a", "b", "c"]})
        >>> D = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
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
        return self._take_rows(_row_positions(i, self.n))

    def _scale_vector(self, s: Any, divide: bool) -> tuple[np.ndarray, Any]:
        if isinstance(s, _LocalMatrix):
            raise ValueError("`*` and `/` between two designs are not supported.")
        index = _check_labels(self, s)
        a = as_row_scale(s, self.n)
        if a.ndim > 1 or a.size not in (1, self.n):
            raise length_error("A design can only be scaled by a number, or by one value", self.n, a)
        a = a.reshape(-1)
        if divide:
            a = 1.0 / a
        if not (a.flags.c_contiguous and a.flags.aligned):
            a = np.require(a, requirements=["C", "A"])
        return a, index

    def __mul__(self, s: Any) -> Any:
        """Scale each row of ``D`` by a scalar or its own value in ``s``.

        Successive scales apply in order and survive ``D[i]``. Predictions,
        sums and scores use the rounded entries. In a product of two
        designs an unpaired final scale can serve as a separate weight.
        For example, ``D.T @ (s[:, None] * D)`` can retain a product residual
        that would be lost by rounding the scaled entry first.
        """
        return self._scaled(s)

    __rmul__ = __mul__

    def __truediv__(self, s: Any) -> Any:
        """Divide by a row scale, or entrywise for a matrix of the same shape."""
        if isinstance(s, np.ndarray) and self.p > 1 and s.shape == self.shape:
            return np.asarray(self) / floats(s)
        return self._scaled(s, divide=True)

    def __neg__(self) -> Any:
        return self._scaled(-1.0)

    def __pos__(self) -> Any:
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


class Design(_LocalMatrix):
    """A model matrix, described by its terms instead of stored.

    Built from a formula by formulaic's functions with
    ``materializer=XtX.FormulaicMaterializer``, or by :func:`from_blocks` or
    :func:`from_array`. For a formula, ``np.asarray(D)`` matches formulaic's
    dense matrix exactly for finite values, including the sign of zero.
    Infinities keep their signs and NaNs occupy the same cells regardless
    of their payloads. See :class:`FormulaicMaterializer` for differences
    in numeric interactions and factor handling.

    Products such as ``D @ B``, ``D.T @ Y`` and ``D.crossprod()`` can work
    directly from factor codes and numeric columns. Their rounding can
    differ from arithmetic on the dense matrix.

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
        The column names in matrix order. For a formula these match
        formulaic's names and identify the same terms and contrasts.
    model_spec : formulaic.ModelSpec or None
        What describes the design to formulaic: ``D.model_spec.get_model_matrix(data)`` is
        the same design on new data (None for a design without a formula).
    index :
        The row labels of the data, retained positions for unlabelled blocks, or None.
    structured : bool
        Whether the products use the structured kernels (see the property).
    """

    # Generated block positions are a display index only. Identity makes
    # an explicit replacement, even a numeric array, real row labels.
    _positions = None

    @property
    def _labels(self):
        index = vars(self).get("index")
        return None if index is self._positions else index

    def __init__(self, structure: Structure | None = None, dense: np.ndarray | None = None,
                 names: list[str] | None = None, spec: Any = None, index: Any = None,
                 dtypes: list[np.dtype] | None = None, backend: Any = None):
        masked = np.ma.isMaskedArray(dense)
        if masked:
            # Native descriptors read raw doubles. Resolve the mask here,
            # before any operation can observe the hidden payload.
            dense = _immutable(floats(dense, "dense"))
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
        # Row order is distinct from a layout or a partition. Gathers keep
        # the same token, without retaining an entire parent matrix.
        self._row_origin = uuid4().bytes
        self._row_selection = structure.kept if structure is not None else None
        self._row_source = structure is not None and structure.data is not None
        self._other_orders = ()
        self._cache: dict[str, Any] = {}
        self._scale: _Scale = None
        # dense storage that may alias the caller's array (qr() then factors a copy): storage passed to the
        # constructor is, unless XtX allocated it (then marked owned)
        self._shared = dense is not None and not masked
        # what column() reads: (data, positions in it of the rows of the design or None for all of them, context); the
        # data by reference, not copied
        self._src: tuple | None = None
        if structure is not None and structure.data is not None:
            self._src = (structure.data, structure.kept, structure.context)

    # ------------------------------------------------------------------
    # The structure
    # ------------------------------------------------------------------

    def _threads(self) -> int:
        return n_threads()

    @classmethod
    def _owned_dense(cls, matrix, **metadata):
        out = cls(dense=_immutable(matrix), **metadata)
        out._shared = False
        return out

    def __getstate__(self):
        # Rebuild native descriptors and validation facts on the receiving side.
        state = super().__getstate__()
        state["_cache"] = {}
        return state

    def __setstate__(self, state):
        origin = state.get("_row_origin")
        if (type(origin) is not bytes or len(origin) != 16
                or not {"_row_selection", "_row_source", "_other_orders"} <= state.keys()):
            raise ValueError("Unsupported XtX design layout. Rebuild the design before saving it again.")
        self.__dict__.update(state)
        if self._dense is not None and not self._shared:
            self._dense = _immutable(self._dense)
        # Reattach only generated positions to the restored immutable
        # array. An explicit replacement index supplies observation labels.
        if self._positions is not None and vars(self).get("index") is self._positions:
            if self._structure.index is None:
                del self.index, self._positions
            else:
                self.index = self._positions = self._structure.index
        if self._row_selection is not None:
            kept = self._structure.kept if self._structure is not None else None
            self._row_selection = kept if kept is not None else _immutable(self._row_selection)
            if self._src is not None:
                self._src = (self._src[0], self._row_selection, self._src[2])

        if self._other_orders:
            if any(type(o.origin) is not bytes or len(o.origin) != 16 for o in self._other_orders):
                raise ValueError("Unsupported XtX design layout. Rebuild the design before saving it again.")
            self._other_orders = tuple(o.snapshot() for o in self._other_orders)

    def _inherit_orders(self, orders, rows=None):
        """Preserve every checked source position without retaining parent designs."""
        from ._groups import _RowOrder, _snapshot_index

        # The inputs have already passed the pairwise alignment check.
        # Their labels agree. Keep one detached index and the positions
        # for every distinct origin, including raw matrices without labels.
        index = next((o.index for o in orders if o.index is not None), None)
        if index is not None:
            self.index = _snapshot_index(index if rows is None else index.take(rows))
            self._structure.index = self.index

        sources = {}
        for order in orders:
            if order.origin is None or order.origin in sources:
                continue
            selection = order.selection
            if rows is not None:
                selection = rows if selection is None else selection[rows]
            sources[order.origin] = _RowOrder(order.origin, _snapshot_index(selection), None, order.source)
        if sources:
            # Keep labels attached to their original positional identity,
            # including when unlabelled columns preceded them in a stack.
            primary = next((o.origin for o in orders if o.index is not None and o.origin is not None),
                           next(iter(sources)))
            main = sources.pop(primary)
            self._row_origin, self._row_selection, self._row_source = main.origin, main.selection, main.source
            self._other_orders = tuple(sources.values())

    def _owns_storage(self) -> bool:
        """Is the unscaled matrix independent of caller-supplied arrays?"""
        return not (self._shared if self._dense is not None else self._structure.borrowed)

    def _owned_cache(self, key, factory, *args):
        """Only cache facts about private unscaled storage. Scales are checked separately."""
        if not self._owns_storage():
            return factory(*args)
        if key not in self._cache:
            self._cache[key] = factory(*args)
        return self._cache[key]

    def _same_base(self, other: Design) -> bool:
        """Do these views share the same data and caches before row scaling?"""
        return (self._cache is other._cache and self._structure is other._structure
                and self._dense is other._dense)

    def _matrix_view(self) -> np.ndarray | None:
        """Borrow a complete unscaled numeric block, preserving formula metadata."""
        if self._scale is not None:
            return None
        if self._dense is not None:
            return self._dense
        blocks = self._structure.schema.blocks
        if len(blocks) == 1 and len(blocks[0].inputs) == 1:
            slot, _ = blocks[0].inputs[0]
            if slot.kind == "n":
                return self._structure.buffers[slot.var].array
        return None

    def _core_design(self) -> Any:
        """The design as the kernels read it, checked when it is made."""
        core = self._cache.get("core")
        if core is None:
            core = self._structure.native()
            self._cache["core"] = core
        return core

    @property
    def structured(self) -> bool:
        """Do the products use the structured kernels? False for a dense
        design, or when a variable is not finite or so large that
        regrouping the products could overflow. The products then go
        row by row through the entries of each row that can be non-zero
        (the row-entry kernels of the C core, shared with R), with the
        missing values and infinities of the dense matrix, and its products
        up to rounding."""
        return self._verdict() == 1

    def _verdict(self) -> int:
        """1: the structured kernels apply; 2: only to products with vectors, sums and diagonals; 0: not at all."""
        if self._scale is not None:
            return self._unscaled()._verdict()
        if self._structure is None:
            return 0
        return self._owned_cache("struct_ok", _core.struct_ok, self._core_design(), _core.TABLE_CAP)

    def _fill_rows(self, i0: int, i1: int, *, copy: bool = False) -> np.ndarray:
        """Internal readers may borrow a matrix block. Public conversions need independent storage."""
        if self._scale is not None:
            out = self._unscaled()._fill_rows(i0, i1, copy=True)
            return _scale_entries(out, self._scale, slice(i0, i1))
        matrix = self._matrix_view()
        if matrix is not None:
            rows = matrix[i0:i1]
            return np.array(rows, dtype=np.float64, copy=True) if copy else rows
        if i0 == 0 and i1 == self.n:
            return _core.fill(self._core_design(), self._threads())
        terms = self._structure.core(slice(i0, i1))
        return _core.fill(_core.Design(i1 - i0, self.p, terms), self._threads())

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------

    def to_numpy(self) -> np.ndarray:
        """The dense matrix (n x p, float64)."""
        return self._fill_rows(0, self.n, copy=True)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if copy is False:
            if self._dense is None or self._scale is not None or (
                dtype is not None and np.dtype(dtype) != self._dense.dtype
            ):
                raise ValueError("Cannot convert this design without a copy")
            if self._shared:
                return self._dense.view()
            # Give exported arrays their own shape and strides, including
            # the base object. Only the immutable bytes need to be shared.
            return _immutable(self._dense)
        return super().__array__(dtype, copy)

    def to_formulaic(self, output: str | None = None) -> Any:
        """The design as formulaic's ``ModelMatrix``, with its column names,
        column order and row labels where the format supports them.
        For a formula, the ``model_spec`` preserves the meaning of the
        columns when applied to new data.

        The values are always those of the design's float64 matrix,
        ``np.asarray(D)`` (interactions of narrow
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
        the data, such as polars); by default, the one that formulaic chooses for the
        data.
        """
        if self._scale is not None:
            raise ValueError("a scaled design is not a formulaic model matrix; use `np.asarray(D)`.")
        spec = self.model_spec
        if output is None:
            output = "pandas" if self._backend is None else "narwhals"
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
        if spec is not None:
            spec = spec.update(materializer="pandas" if self._backend is None else "narwhals", output=output)
        return F.ModelMatrix(m, spec=spec)

    def to_sparse(self, format: str = "csc") -> Any:
        """Convert the design to a SciPy sparse matrix.

        Parameters
        ----------
        format : {"csc", "csr"}
            Compressed sparse columns (built directly from the rows'
            entries) or rows (converted from it).

        Returns
        -------
        scipy.sparse.csc_matrix or scipy.sparse.csr_matrix
            The ``n x p`` float64 matrix ``scipy.sparse.csc_matrix(np.asarray(D))``
            (or ``csr_matrix``). Both ``+0`` and ``-0`` are omitted. Nonzero
            finite values, signed infinities and NaNs are stored explicitly.
            A row scale (``s * D``)
            is applied. The indices are int32, or int64 when the rows or the
            stored entries exceed the int32 range. Structured designs
            with finite scales emit sparse entries directly. A nonfinite
            scale must also multiply implicit zeros. Such scales and
            scaled numeric matrices use dense blocks of rows.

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
        >>> from formulaic import model_matrix
        >>> d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "f": ["a", "b", "c"]})
        >>> D = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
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

        scales = _scales(self._scale)
        # A non-finite multiplier meets every implicit zero. Bound the
        # temporary dense rows even when just one scale is non-finite.
        if self._dense is not None or any(not _core.all_finite(s) for s in scales):
            if not scales or not self.n:
                return scipy.sparse.csc_matrix(self._fill_rows(0, self.n), dtype=dtype)
            blocks = [scipy.sparse.csc_matrix(a, dtype=dtype) for _, _, a in _ops.dense_chunks(self)]
            return scipy.sparse.vstack(blocks, format="csc")
        # int64 indices beyond int32
        indptr, indices, data = _core.sparse(self._core_design(), False, self._threads())
        _scale_entries(data, self._scale, indices)
        if data.dtype != dtype:
            data = data.astype(dtype)
        m = scipy.sparse.csc_matrix((data, indices, indptr), shape=(self.n, self.p))
        if scales:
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

    def _tmatmul(self, y: np.ndarray) -> np.ndarray:
        if self._dense is not None and self._scale is None:
            return self._dense.T @ y
        if self._scale is None and self._verdict() and _core.all_finite(y):
            return _ops.xty(self, y)
        return _rows.crossprod(self, y)

    def _matmul(self, b: np.ndarray) -> np.ndarray:
        if self._scale is None:
            if self._dense is not None:
                return self._dense @ b
            if self._verdict() and np.all(np.isfinite(b)):
                return _ops.mult(self, np.asfortranarray(b))
        # The scales belong to the entries, before projection and summation.
        return _rows.mult(self, b)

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
        >>> from formulaic import model_matrix
        >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, np.nan, 3.0, 5.0]})
        >>> D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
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
        data, kept, context = self._src
        return _evaluate_column(expr, data, np.arange(self.n) if kept is None else kept, context)

    # ------------------------------------------------------------------
    # Rows: selection and scaling (R: `D[i, ]` and `s * D`)
    # ------------------------------------------------------------------

    def _unscaled(self, index=None) -> "Design":
        """The same design without its row scale (sharing the structure and
        the caches, which do not depend on the scale)."""
        out = object.__new__(Design)
        out.__dict__.update(self.__dict__)
        out._scale = None
        if index is not None and self._labels is None:
            # A labelled scale may be the only source of observation
            # labels. Subsequent products and grouped sums must check it.
            out.index = index
        return out

    def _take_rows(self, rows: np.ndarray) -> "Design":
        out = self._rows(rows)
        if self._scale is not None:
            out._scale = _take_scales(self._scale, rows)
        return out

    def _rows(self, rows: np.ndarray) -> "Design":
        """The unscaled design of the rows ``rows`` (valid positions)."""
        base = self._unscaled()
        source = base._row_selection
        selected = _immutable(rows if source is None else source[rows])
        index = vars(base).get("index")
        if "index" not in vars(base):
            index = selected
        elif index is not None and hasattr(index, "take"):
            index = index.take(rows)
        elif index is not None:
            index = None
        if base._structure is None:
            out = Design._owned_dense(base._dense.T.take(rows, axis=1).T, names=base.columns, spec=base.model_spec,
                                      index=index, dtypes=base._dtypes, backend=base._backend)
        else:
            out = Design(structure=base._structure.map_buffers(lambda b: b.array[rows], n=len(rows), index=index,
                                                              kept=selected))
        if index is not None and base._labels is None:
            out._positions = out.index
        out._row_origin = base._row_origin
        out._row_selection = selected
        out._row_source = base._row_source
        if base._other_orders:
            from ._groups import _RowOrder

            out._other_orders = tuple(_RowOrder(o.origin, selected if o.selection is source else
                                                 _immutable(rows if o.selection is None else o.selection[rows]),
                                                 None, o.source) for o in base._other_orders)
        if base._src is not None:
            out._src = (base._src[0], selected, base._src[2])
        return out

    def _scaled(self, s: Any, divide=False) -> "Design":
        a, index = self._scale_vector(s, divide)
        out = self._unscaled(index)
        out._scale = _append_scale(self._scale, a)
        return out


class Transposed(TransposedMatrix):
    """X' of a design: ``D.T @ Y``."""

    def __init__(self, design: _LocalMatrix):
        self.design = design

    def __matmul__(self, Y: Any) -> np.ndarray:
        D = self.design
        Y = unwrap(Y)
        if Y is D:
            return D.crossprod()
        if isinstance(Y, _LocalMatrix):
            return D.crossprod(Y)
        _check_labels(D, Y)
        y, vec = _as_float_matrix(Y, D.n, "Y")
        return D._product(y, vec, transpose=True)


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
    if hasattr(data, "iloc"):  # pandas
        s = data[name]
        if s.ndim != 1:
            raise KeyError(name)
        if getattr(s.dtype, "numpy_dtype", None) is not None and s.dtype.kind in "biuf":  # (nullable: NaN)
            return s.to_numpy(dtype=np.float64, na_value=np.nan)
        return s.to_numpy()
    if isinstance(data, dict):
        return np.asarray(data[name])
    import narwhals as nw

    frame = nw.from_native(data, eager_only=True)
    if name not in frame.columns:  # (polars has an exception of its own)
        raise KeyError(name)
    return frame.get_column(name).to_numpy()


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
    if hasattr(res, "to_numpy"):
        res = res.to_numpy()
    res = np.asarray(res)
    n = len(kept)
    if res.dtype.kind not in "biuf":
        raise TypeError(f"`{expr}` is not numeric (its values are {res.dtype}): `column()` returns a float64 vector.")
    if res.shape != (n,):
        raise ValueError(f"`{expr}` must give one value per row ({n} rows), not an array of shape {res.shape}.")
    return res.astype(np.float64)


def _is_design(x: Any) -> bool:
    """A design, a combination of designs or columns of one, in memory or in a database."""
    from ._remote import _RemoteRows

    return isinstance(x, (_RemoteRows, _LocalMatrix))


def from_array(X: Any, *, names: Any = None) -> Any:
    """A numeric matrix as a design, with the operations of designs.

    It stays dense: the savings in time and memory come from factors, which a formula
    (:data:`FormulaicMaterializer`) or :func:`from_blocks` describes.

    A design is returned as it is, so that a function can call ``X = XtX.from_array(X)`` on its input, whether that
    is an array, a data frame, a model matrix of formulaic or a design.

    Parameters
    ----------
    X
        A 2-d numeric array, or a data frame of numeric columns. A column-major float64 array can share
        storage with the design. Leave it unchanged while the design is in use.
        Or a design of any kind: a :class:`Design`, also scaled (``s * D``), a difference
        ``D1 - D0``, columns ``D[:, j]``, or a :class:`RemoteDesign`.
    names
        The names of the columns. By default those of a data frame, or ``x0``, ``x1``, ...

    Examples
    --------
    >>> import numpy as np, XtX
    >>> D = XtX.from_array(np.array([[1.0, 2.0], [1.0, 3.0]]), names=["one", "x"])
    >>> D.crossprod()
    array([[ 2.,  5.],
           [ 5., 13.]])
    >>> D[:, "x"].sum()
    array([5.])
    """
    if isinstance(X, str):
        raise TypeError("`X` must be a numeric matrix. For a formula, use formulaic's functions with "
                        "`materializer=XtX.FormulaicMaterializer`.")
    if _is_design(D := unwrap(X)):
        if names is not None:
            raise TypeError("`names` is for a numeric matrix: a design has names.")
        return D
    A = floats(np.asanyarray(X), "`X`")
    if A.ndim != 2:
        raise ValueError("`X` must be a matrix, with two dimensions.")
    if names is None and hasattr(X, "columns"):
        names = X.columns
    if names is not None:
        names = [str(nm) for nm in names]
        if len(names) != A.shape[1]:
            raise ValueError(f"`names` must have one name per column: {A.shape[1]}, not {len(names)}.")
    index = getattr(X, "index", None) if hasattr(X, "columns") else None
    if callable(index):
        index = None
    # Immutable arrays can share their bytes with private shape metadata.
    # Borrow other compatible inputs for the duration of each operation.
    if not _byte_backed(A) and A.flags.f_contiguous and A.flags.aligned and not isinstance(X, (list, tuple)) and (
            not isinstance(X, np.ndarray) or np.may_share_memory(A, X)):
        return Design(dense=A.view(), names=names, index=index)
    return Design._owned_dense(A, names=names, index=index)


def _is_symmetric(V: np.ndarray) -> bool:
    return bool(np.array_equal(V, V.T))


def quadratic_diagonal(x: Any, V: Any) -> Any:
    """diag(X V X'), the quadratic form of each row: ``((X @ V) * X).sum(1)``.

    With the covariance matrix of the coefficients, these are the variances of the predictions ``x @ b``.

    Parameters
    ----------
    x
        A design of any kind, also ``D1 - D0`` and ``D[:, j]``, or a numeric matrix.
    V
        A finite square matrix with one row and one column per column of ``x``. It can be asymmetric.

    Returns
    -------
    numpy.ndarray or RemoteColumn
        An array with one value per row, or a lazy column for a remote design.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2, 4, 3], "x": [1.0, 2, 3, 4]})
    >>> D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
    >>> bread = np.linalg.inv(D.crossprod())
    >>> e = d["y"] - D @ (bread @ (D.T @ d["y"]))
    >>> V = bread * (e @ e) / (D.n - D.p)
    >>> np.sqrt(XtX.quadratic_diagonal(D, V)).round(3)  # the standard errors of the fitted values
    array([0.794, 0.52 , 0.52 , 0.794])
    """
    x, V = unwrap(x), floats(V, "`V`")
    if hasattr(x, "_remote_quad"):  # (a remote design: a lazy column)
        return x._remote_quad(V)
    if hasattr(x, "_quad"):  # (a combination of designs or a column subset)
        if V.shape != (x.p, x.p):
            raise ValueError(f"`V` must be {x.p} x {x.p}.")
        if not np.all(np.isfinite(V)):
            raise ValueError("`V` must be finite.")
        return x._quad(V)
    if not isinstance(x, Design):
        X = floats(np.asanyarray(x), "`x`")
        if X.ndim != 2:
            raise ValueError("`x` must be a design or a matrix.")
        if V.shape != (X.shape[1], X.shape[1]) or not np.all(np.isfinite(V)):
            raise ValueError(f"`V` must be a finite {X.shape[1]} x {X.shape[1]} matrix.")
        # (the core reads columns: a copy in that order would cost more than it saves)
        out = _core.dense_quad(X, V, n_threads()) if X.flags.f_contiguous else None
        return np.sum((X @ V) * X, axis=1) if out is None else out
    if V.shape != (x.p, x.p):
        raise ValueError(f"`V` must be {x.p} x {x.p}.")
    if not np.all(np.isfinite(V)):
        raise ValueError("`V` must be finite.")
    if x._scale is not None:
        return _rows.quad(x, V)
    # R's rule (xtx_quad in primitives.R): the tables, unless the design is
    # wide and sparse and V symmetric (the row kernel is then faster, and
    # keeps the cancellation of a non-symmetric V in the tables).
    # The tables also need V within the range where their sums cannot
    # overflow, and give way to the row kernel when they return non-finite
    # values.
    if x.structured and _core.safe_product(V):
        if _ops.quad_sparse_rows(x) and _is_symmetric(V):
            from ._plan import primitive

            out = primitive(x, "quadratic", V)
        else:
            out = _ops.quad(x, V)
        if out is not None and _core.all_finite(out):
            return out
    if x._structure is not None:
        return _rows.quad(x, V)
    out = _core.dense_quad(x._dense, V, x._threads())
    if out is not None:
        return out
    out = np.empty(x.n)
    for i0, i1, X in _ops.dense_chunks(x):
        out[i0:i1] = np.sum((X @ V) * X, axis=1)
    return out


def _statistic_matrix(x):
    """Borrow numerical arrays for one reduction, converting only the active panel."""
    names = None
    if type(x) in (list, tuple):
        x = np.asanyarray(x)
    if not isinstance(x, _LocalMatrix) and np.ndim(x) == 1:
        # A Series has observation labels. Index.to_frame() would invent
        # labels from the values themselves and could even add columns.
        index = getattr(x, "index", None)
        if index is not None and not callable(index) and hasattr(x, "to_frame"):
            x = x.to_frame()
        else:
            if getattr(x, "name", None) is not None:
                names = [str(x.name)]
            x = np.asanyarray(x)[:, None]
    if type(x) is np.ndarray and x.ndim == 2 and x.dtype.kind in "biuf" and np.can_cast(x.dtype, np.float64):
        return Design(dense=x.view(), names=names)
    return from_array(x, names=names)


def design_statistic(x: Any, stat: str = "sum", by: Any = None, *, weights: Any = None) -> Any:
    """Column statistics, or grouping diagnostics.

    Parameters
    ----------
    x
        A design, vector, array of columns, remote column expression or grouping made by
        :func:`design_groups`. Remote expressions can be reused in successive
        grouped reductions without collecting their rows.
    stat
        For columns use ``"sum"``, ``"mean"``, ``"var"``, ``"sd"``, ``"min"``, ``"max"``, ``"nobs"`` or
        ``"varying"``. Variance and standard deviation use the sample denominator n - 1
        and are NaN for fewer than two observations. Missing values propagate except
        for ``"nobs"``, which counts nonmissing entries. ``"varying"`` returns one flag
        per column indicating whether it varies within any group. A known variation
        takes precedence over missing results in other groups.

        Local sums use the same arithmetic checks with or without groups.
        An unweighted mean can remain finite even when its sum overflows.
        For example, averaging two copies of the largest finite float64
        gives that same value.

        For a grouping g, ``"counts"`` gives
        the number of rows per level. ``"nested"`` tests whether each observed
        level of g belongs to a single level of the grouping in ``by``.
        ``"balanced"`` tests for equal observed group sizes or, with a second
        grouping in ``by``, equal counts for every pair of observed levels,
        including a check for missing pairs. Diagnostics are unweighted.

        ``"occupied"`` counts observed groups, ``"singletons"`` counts groups of
        size one, and ``"min_size"`` and ``"max_size"`` give the smallest and
        largest observed sizes (zero on empty data). With ``by``, these refer
        to occupied pairs. ``"components"`` requires ``by`` and counts connected
        components of the bipartite graph linking the two groupings.
    by
        None, or the name of a variable of the data of the design (a string),
        or one group label per row (an array, a pandas Series, a
        polars Series): then one row of results per group, sorted by value
        (also a categorical; strings with upper case before lower case).
        A missing label is an error. Or a :class:`Groups` made by
        :func:`design_groups` on this design (rows in the order of its
        levels). For a remote design: a column of the table, a SQL
        expression (a string) or a column of the design, sorted by value
        (also an ENUM), or a :class:`RemoteGroups` made by
        :func:`design_groups` on this design.
    weights
        One weight per row. For ``"sum"`` and ``"mean"``, weights may have
        either sign. In memory, ``weights=w`` computes a checked dot product
        of each column with ``w``. Scaling the design first (``w * D``) rounds
        each product before summation. The totals can differ when terms
        cancel or a product overflows.

        Within each group, ``design_statistic(D, "mean", by=g, weights=w)``
        divides by the sum of the group's weights. With a zero divisor,
        a zero total gives NaN and a nonzero finite total gives signed
        infinity in memory. ``design_statistic(w * D, "mean", by=g)`` divides
        by the group size. Without ``by``, the same rules use all rows.

        For ``"var"`` and ``"sd"``, weights are finite nonnegative integer
        frequencies. A zero frequency excludes the row, even if its value
        is missing. The other column statistics do not accept weights.

    Returns
    -------
    For a grouping, an array of counts in level order, a scalar count or
    a boolean. Remote groupings reuse scalar summaries. Connectivity can
    require one edge per occupied pair. Make fresh designs and groupings
    after changing the source data.

    For columns, an array with one value per column (``by=None`` or ``stat="varying"``), or a
    :class:`GroupStatistics` with one row per group. With a remote grouping
    made with ``lazy=True``, its ``.values`` can be lazy. Use ``g @ result``
    or ``s = result.values; s.T @ s`` to stay in SQL, or ``result.to_numpy()``
    to read the matrix. Frequency-weighted variances and standard deviations
    return arrays of group results. Weighted means outside DuckDB
    can also use the ordinary array path.

    Notes
    -----
    Local sums and the sums used in means share the cancellation checks
    of ``g.T @ x``. With fixed inputs and execution settings, each finite
    sum repeats bit for bit. Changing the thread count or platform can
    change rounding while preserving the same accuracy target.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": [1.0, 2, 3, 4], "firm": ["b", "a", "b", "b"]})
    >>> D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
    >>> XtX.design_statistic(D, "max")
    array([1., 4.])
    >>> s = XtX.design_statistic(D, "mean", by="firm")  # or by=d["firm"]
    >>> s.index.tolist(), s["x"]
    (['a', 'b'], array([2.        , 2.66666667]))

    Sum scores within clusters using a dot product with the residuals.

    >>> e = np.array([1.0, -1, 0, 1])
    >>> XtX.design_statistic(D, "sum", by="firm", weights=e).values
    array([[-1., -2.],
           [ 2.,  5.]])

    A weighted mean and the mean of scaled rows use different divisors.

    >>> w = np.array([1., 2., 1., 2.])
    >>> XtX.design_statistic(D, "mean", by="firm", weights=w)["x"]
    array([2., 3.])
    >>> XtX.design_statistic(w * D, "mean", by="firm")["x"]
    array([4., 4.])
    """
    x = unwrap(x)
    from ._groups import Groups, GroupStatistics, _group_diagnostic, _local_partition, _row_orders
    from ._remote_groups import RemoteGroups

    if isinstance(x, (Groups, RemoteGroups)):
        return _group_diagnostic(x, stat, by, weights)
    if stat in ("var", "sd", "min", "max", "nobs", "varying"):
        from ._statistics import statistic

        return statistic(x, stat, by, weights)
    if stat not in ("sum", "mean"):
        raise ValueError('`stat` must be "sum", "mean", "var", "sd", "min", "max", "nobs" or "varying".')
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled
    from ._remote_columns import RemoteColumn

    if isinstance(x, RemoteColumn):
        from ._statistics import _remote

        return _remote(x, stat, by, weights)
    if isinstance(x, (RemoteDesign, RemoteScaled)):
        if by is not None and not isinstance(by, (str, RemoteColumn, RemoteGroups)):
            raise TypeError("For a remote design `by` is a column of the table, a SQL expression (a string) or a "
                            "column of the design.")
        if isinstance(by, RemoteGroups):
            from ._remote_groups import _Grouped

            values = by._statistic(x._base, stat, weights, x._s)
            return GroupStatistics(values, x.columns, None if isinstance(values, _Grouped) else by.levels)
        return x._statistic(stat, by, weights)
    x = _statistic_matrix(x)
    orders = _row_orders(x) + _row_orders(weights) if by is not None else ()
    if by is None:
        return x.mean(weights=weights) if stat == "mean" else x.sum(weights=weights)
    wv = _as_weights(weights, x.n)
    if isinstance(by, RemoteGroups):
        raise TypeError("`by` is a grouping of a remote design, and `x` is an in-memory design.")
    codes, G, levels, counts = _local_partition(by, x, orders, need_counts=stat == "mean" and wv is None)
    if stat == "mean" and wv is None:
        S = _rows.mean(x, codes=codes, counts=counts)
    else:
        S = _rows.totals(x, codes, G, wv)
        if stat == "mean":
            with np.errstate(invalid="ignore", divide="ignore"):
                S = S / _rows.totals(wv, codes, G)[:, None]
    return GroupStatistics(S, x.columns, levels)


def design_finite(x: Design) -> bool:
    """Are all entries of the design finite? Checked from the variables
    (without forming the matrix) when they are finite and far from
    overflow; exactly otherwise."""
    x = unwrap(x)
    from ._remote import _RemoteRows

    if isinstance(x, _RemoteRows):
        raise NotImplementedError("design_finite() is not available on a remote design, whose rows stay in the "
                                  "database (rows with a missing variable are left out).")
    if hasattr(x, "_finite"):  # (a combination of designs or a column subset)
        return bool(np.all(x._finite()))
    if not isinstance(x, Design):
        return bool(np.all(np.isfinite(floats(np.asanyarray(x), "`x`"))))
    if x.n == 0 or x.p == 0:
        return True
    if x._scale is not None:
        return bool(np.all(_rows.finite(x)))
    if x.structured:
        return True
    if x._structure is not None:
        return x._owned_cache("finite", lambda: bool(np.all(_rows.finite(x))))
    return x._owned_cache("finite", _core.all_finite, x._dense.T)
