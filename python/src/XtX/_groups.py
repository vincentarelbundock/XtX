"""Groupings of the rows of a design (a port of r/R/groups_public.R).

A :class:`Groups` gives each row of a design the number of its group, from
the values of one or more key variables: int32 codes ``1..G``, one per level
of the key. Grouped sums, lookups of a value per group and crosstabs work
from the codes with the kernels of the C core (core/groups.c), without
forming the ``n x G`` indicator matrix.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._numpy import _is_operand, as_row_scale, floats, length_error, unwrap
from . import _core
from ._optional import F, pd
from ._structure import _byte_backed, _immutable


@dataclass(eq=False)
class WeightedGroups:
    group: object
    weights: object
    orders: tuple = ()


class _Coded:
    """A categorical variable: the 0-based code of each row (-1: missing) and the categories, in their order."""

    ndim = 1

    def __init__(self, codes: Any, categories: Any):
        self.codes = np.asarray(codes)
        self.categories = np.asarray(categories)

    def __len__(self) -> int:
        return len(self.codes)

    def values(self) -> np.ndarray:
        """The category of each row (None where it is missing)."""
        missing = self.codes < 0
        if not missing.any():
            return self.categories[self.codes]
        out = np.full(len(self), None, dtype=object)
        out[~missing] = self.categories[self.codes[~missing]]
        return out


def _values(v: Any) -> Any:
    """A key variable as a numpy array, or :class:`_Coded` for a categorical. The types of other libraries are
    recognized by what they offer: none is imported."""
    if np.ma.isMaskedArray(v) and np.ma.is_masked(v):
        # Keep a missing marker for the levels= lookup. Converting integer
        # keys to float to hold NaN would round large identifiers.
        if v.dtype.kind in "mM":
            return v.filled(np.array("NaT", dtype=v.dtype)[()])
        values = np.array(v, dtype=object, copy=True)
        values[np.ma.getmaskarray(v)] = None
        return values
    if hasattr(v, "codes") and hasattr(v, "categories"):  # a pandas Categorical
        return _Coded(v.codes, v.categories)
    if hasattr(getattr(v, "dtype", None), "categories") and hasattr(getattr(v, "cat", None), "codes"):  # its Series
        return _Coded(v.cat.codes, v.cat.categories)
    if hasattr(v, "to_native"):  # narwhals
        return _values(v.to_native())
    if hasattr(v, "to_physical"):  # polars
        kind = type(v.dtype).__name__
        if kind == "Enum":  # all its categories, in their order
            return _Coded(v.to_physical().cast(int).fill_null(-1).to_numpy(), v.dtype.categories.to_numpy())
        if kind == "Categorical":  # the categories that occur, in order of appearance
            return _first_seen(v.cast(str).to_numpy())
    if hasattr(v, "combine_chunks"):  # a pyarrow ChunkedArray
        v = v.combine_chunks()
    if hasattr(v, "dictionary_encode"):  # a pyarrow Array
        if hasattr(v, "dictionary") and hasattr(v, "indices"):
            return _Coded(v.indices.fill_null(-1).to_numpy(zero_copy_only=False),
                          v.dictionary.to_numpy(zero_copy_only=False))
        return v.to_numpy(zero_copy_only=False)
    if hasattr(v, "to_numpy") and not isinstance(v, np.ndarray):
        return v.to_numpy()
    # NumPy can promote mixed labels to strings (even NaN becomes "nan")
    # or round large integers to floats before we have assigned codes.
    if isinstance(v, (list, tuple)) and v and any(type(x) is not type(v[0]) for x in v):
        return _objects(v)
    return np.asarray(v)


def _first_seen(a: np.ndarray) -> _Coded:
    """Labels (None where missing) as a categorical, its categories in order of first appearance."""
    values = a.tolist()
    at = {v: k for k, v in enumerate(dict.fromkeys(v for v in values if v is not None))}
    codes = np.fromiter((at.get(v, -1) for v in values), dtype=np.int32, count=len(a))
    return _Coded(codes, _objects(at))


def _objects(x: Any) -> np.ndarray:
    return np.fromiter(x, dtype=object, count=len(x))


def _key_variable(v: Any, name: str) -> tuple[Any, Any]:
    """A key variable as the core takes it, numbers, times or the codes 1..K of ordered values, and the function that
    gives its levels from those that the core returns."""
    if isinstance(v, _Coded):
        return (v.codes.astype(np.int32) + 1, len(v.categories)), lambda k: v.categories[k - 1]
    a = np.asarray(v)
    if a.ndim != 1:
        raise ValueError(f"`key`: variable `{name}` must be a vector.")
    if a.dtype.kind in "biufmM":  # (booleans give integer levels)
        return a, lambda k: k if a.dtype.kind == "b" else k.astype(a.dtype, copy=False)
    # Other values: equal and in order as Python has them, a missing one with the code 0.
    values = a.tolist()
    at = dict.fromkeys(values, 0)
    try:
        levels = _sorted([u for u in at if not _is_missing(u)])
    except TypeError as e:
        raise ValueError(f"`key`: variable `{name}` has values that cannot be ordered.") from e
    at.update(zip(levels, range(1, len(levels) + 1)))
    codes = np.fromiter(map(at.__getitem__, values), dtype=np.int32, count=len(values))
    levels = _objects(levels) if a.dtype.kind == "O" else np.asarray(levels, dtype=a.dtype)
    return (codes, len(levels)), lambda k: levels[k - 1]


def factorize(names: list[str], cols: list[Any]) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """The groups of the rows by the variables of a key: the codes (int32, 1..G), G and the levels of each variable.
    A missing value is an error. The core decides the rest (keys.c), as in R."""
    return _partition(names, cols)[:3]


def _partition(names, cols):
    """Keep counts already computed by the key coder for reusable groups."""
    variables, decode = zip(*(_key_variable(c, nm) for nm, c in zip(names, cols)))
    groups = _core.key_groups(list(variables))
    if isinstance(groups, int):
        raise ValueError(_na_msg(names[groups - 1]))
    codes, G, levels, counts = groups
    return codes, G, [f(k) for f, k in zip(decode, levels)], counts


def _is_missing(x: Any) -> bool:
    """None, NaN, NaT or pandas' NA, whose comparisons have no truth value."""
    if x is None:
        return True
    try:
        return bool(x != x)
    except TypeError:
        return True


def _sorted(levels: list) -> list:
    try:
        return sorted(levels)
    except TypeError:  # numbers, then strings
        return (sorted(v for v in levels if not isinstance(v, str)) + sorted(v for v in levels if isinstance(v, str)))


def _variable(x: Any, name: str, what: str) -> Any:
    """The variable `name` of the data that the design `x` keeps, on its rows, as its data frame holds it (with its
    categories)."""
    if hasattr(x, "_parent"):  # (columns of a design)
        return _variable(x._parent, name, what)
    if hasattr(x, "_parts"):  # (a combination: the data of its two designs)
        v, other = (_variable(d, name, what) for d, _ in x._parts)
        a, b = (pd.Series(_level_values(_values(u))) for u in (v, other))
        if not a.equals(b):
            raise ValueError(f"`{what}`: the variable `{name}` differs between the data of the two designs: pass a "
                             "grouping of one of them, made by `design_groups()`.")
        return v
    if x._src is None:
        if x._dense is not None and name in x.columns:
            return x._dense[:, x.columns.index(name)]
        raise ValueError(f"`{what}`: this design has no data where `{name}` could be found (it was built from a matrix "
                         "or blocks): pass the values, one per row.")
    data, kept, _ = x._src
    if not hasattr(data, "iloc"):  # (polars and pyarrow)
        import narwhals as nw

        data = nw.from_native(data, eager_only=True)
    if name not in data.columns:
        raise ValueError(f"`{what}`: `{name}` is not a variable of the data of the design.")
    return F._take(data[name], kept)


def _by_partition(by: Any, x: Any, orders=None):
    """Bare keys sort by value, including categoricals. Retain the coder's counts."""
    if orders is None:
        orders = _row_orders(x)
    values = _variable(x, by, "by") if isinstance(by, str) else by
    keys = _row_orders(values)
    v = _values(values)
    data = v.codes if isinstance(v, _Coded) else v
    if data.shape != (x.n,):
        raise length_error("`by` must have one value", x.n, data, '`by="name"`')
    _check_orders(orders + keys, x.n)
    codes, G, (labels,), counts = _partition(["by"], [v])
    if isinstance(v, _Coded):
        # Assign ranks to observed categories only. Avoid expanding one
        # Python object per row, even when the level order changes.
        ranks, size, (labels,) = factorize(["by"], [labels])
        if size != G or np.any(ranks[1:] < ranks[:-1]):
            reordered = np.zeros(size, dtype=counts.dtype)
            np.add.at(reordered, ranks - 1, counts)
            codes = np.insert(ranks, 0, 0)[codes]
            G, counts = size, reordered
        data = v.categories
    if labels.dtype.hasobject:
        labels = _copy_labels(labels)
    return codes, G, labels.astype(bool) if data.dtype.kind == "b" else labels, counts


def _by_codes(by: Any, x: Any, orders=None) -> tuple[np.ndarray, int, np.ndarray]:
    """The bare key's codes, group count and labels."""
    return _by_partition(by, x, orders)[:3]


def _local_partition(by, x, orders, *, need_counts=False):
    """Bind a statistic once to a reusable grouping or a bare key."""
    if isinstance(by, Groups):
        by._check_rows(x.n, orders)
        # For matched or restored groups the first count also detects
        # unmatched rows. Do it before requesting the complete codes.
        counts = by._sizes() if need_counts else None
        return by._sum_codes(), by.G, by, counts
    codes, G, labels, counts = _by_partition(by, x, orders)
    return codes, G, {"by": labels}, counts


def _na_msg(name: str) -> str:
    return (f"The grouping variable `{name}` has missing values: every row of the design needs a group. Select the rows "
            "with a group first (in memory, a design of those rows, or `D[mask]`; for a table, a view with "
            f"`WHERE {name} IS NOT NULL`).")


def _key_name(k: Any, default: str) -> str:
    """The name of a key variable that has one (an unnamed polars Series has "")."""
    name = getattr(k, "name", None)
    return default if name is None or name == "" else str(name)


def _key_parts(key: Any, n: int, orders=None):
    """Extract observation labels before converting the key to arrays."""
    if hasattr(key, "iloc") and hasattr(key, "columns"):  # pandas (by position: labels may repeat)
        names, raw = [str(c) for c in key.columns], [key.iloc[:, j] for j in range(key.shape[1])]
    elif hasattr(key, "columns") and hasattr(key, "get_column"):  # polars DataFrame
        names, raw = [str(c) for c in key.columns], [key[c] for c in key.columns]
    elif hasattr(key, "column_names"):  # pyarrow Table
        names, raw = key.column_names, key.columns
    elif isinstance(key, dict):
        names, raw = [str(k) for k in key], key.values()
    elif isinstance(key, (list, tuple)) and len(key) and all(
            isinstance(k, (np.ndarray, list, tuple)) or hasattr(k, "to_numpy") or hasattr(k, "categories")
            for k in key) and not np.isscalar(key[0]):
        names, raw = [_key_name(k, f"key{j + 1}") for j, k in enumerate(key)], key
    else:
        names, raw = [_key_name(key, "key")], [key]
    # A supplied levels table identifies groups, not observations.
    keys = () if orders is None else tuple(order for c in raw for order in _row_orders(c))
    cols = [_values(c) for c in raw]
    if not cols:
        raise ValueError("`key` must hold at least one variable.")
    if len(set(names)) < len(names):  # unique names for the levels' columns
        taken, seen, out = set(names), set(), []
        for nm in names:
            if nm in seen:  # a repeat: the first suffix free among all names
                k = 1
                while f"{nm}{k}" in taken:
                    k += 1
                nm = f"{nm}{k}"
                taken.add(nm)
            seen.add(nm)
            out.append(nm)
        names = out
    for nm, c in zip(names, cols):
        if np.ndim(c) != 1 or len(c) != n:
            data = c.codes if isinstance(c, _Coded) else c
            raise length_error(f"`key`: variable `{nm}` must have one value", n, data, '`key="name"`')
    if orders is not None:
        _check_orders(orders + keys, n)
    return names, cols, keys


def _copy_labels(labels):
    """Return detached results, including the objects inside composite keys."""
    if not labels.dtype.hasobject:
        return labels.copy()
    # Keys must still find the same dictionary entry after a snapshot.
    error = ("Group labels and row indexes must preserve equality and hashes when copied. "
             "Use stable values such as strings or numbers.")
    try:
        result = deepcopy(labels)
        stable = all(a is b or (a == b and b == a and hash(a) == hash(b))
                     for a, b in zip(labels.flat, result.flat))
    except (TypeError, ValueError) as exc:
        raise ValueError(error) from exc
    if not stable:
        raise ValueError(error)
    return result


def _snapshot_index(index):
    if index is None:
        return None
    if not hasattr(index, "equals"):
        a = np.asarray(index)
        if not a.dtype.hasobject:
            return _immutable(a)
        result = _copy_labels(a)
        result.flags.writeable = False
        return result
    # pandas deep copies its storage, but an object column still references
    # the original Python values. Keep index semantics and detach those too.
    if hasattr(index, "levels"):
        return index.copy(deep=True).set_levels([_snapshot_index(v) for v in index.levels])
    if hasattr(index, "categories"):
        return index.copy(deep=True).rename_categories(_snapshot_index(index.categories))
    if getattr(index, "dtype", None) == np.dtype(object):
        return pd.Index(_copy_labels(index.to_numpy()), dtype=object, tupleize_cols=False)
    return index.copy(deep=True)


@dataclass(frozen=True, eq=False)
class _RowOrder:
    """Positions within a design and optional observation labels."""
    origin: Any
    selection: Any
    index: Any
    source: bool = False
    token: object | None = None

    def snapshot(self):
        # Only a private copy can certify a repeated alignment check. Retain
        # its token without keeping the other design or its index alive.
        return _RowOrder(self.origin, _snapshot_index(self.selection), _snapshot_index(self.index),
                         self.source, object())


def _row_orders(x):
    """Keep no raw matrix or data frame alive for an alignment check."""
    from ._design import Design

    if isinstance(x, Design):
        # Composed columns retain the row identity of each contributor.
        # A block's generated offsets are positional. A replacement
        # index, including a NumPy array, supplies real labels.
        index = x._labels
        own = _RowOrder(x._row_origin, x._row_selection, index, x._row_source)
        return (own, *x._other_orders)
    if isinstance(x, np.ndarray):
        return ()  # no observation labels, positional by contract
    from ._algebra import DesignColumns, DesignCombination

    if isinstance(x, DesignColumns):
        return _row_orders(x._parent)
    if isinstance(x, DesignCombination):
        return tuple(order for d, _ in x._parts for order in _row_orders(d))
    index = getattr(x, "index", None)
    return () if index is None or callable(index) else (_RowOrder(None, None, index),)


def _same_index(a, b):
    """A snapshot with the same immutable contents needs no equality scan."""
    return a is b or (_byte_backed(a) and _byte_backed(b) and a.base is b.base
                      and a.shape == b.shape and a.dtype == b.dtype)


def _unique_index(order):
    index = order.index
    # Pandas caches is_unique. A live array alias or a mutable object
    # label can change while that cache survives. Borrow the current
    # values under a fresh Index only when uniqueness is required.
    if (order.token is None and isinstance(getattr(index, "dtype", None), np.dtype)
            and hasattr(index, "to_numpy") and isinstance(index, pd.Index) and not isinstance(index, pd.RangeIndex)):
        index = pd.Index(index.to_numpy(copy=False), dtype=index.dtype, copy=False, tupleize_cols=False)
    return getattr(index, "is_unique", True)


def _check_order(a, b, n):
    # Compare only known row positions and indexes, never independent code
    # vectors. Matching row order does not prove shared factor membership.
    positions = (a.origin is not None and a.origin == b.origin) or (a.source and b.source)
    if positions and not _same_index(a.selection, b.selection):
        left, right = (np.arange(n) if v is None else v for v in (a.selection, b.selection))
        if not np.array_equal(left, right):
            raise ValueError("These are not the same rows in the same order.")
    if a.index is not None and b.index is not None:
        if not _same_index(a.index, b.index):
            same = (a.index.equals(b.index) if hasattr(a.index, "equals") and hasattr(b.index, "equals")
                    else np.array_equal(a.index, b.index))
            if not same:
                raise ValueError("The inputs have different row indexes or row order.")
        if (not positions and a.origin is not None and b.origin is not None
                and not (_unique_index(a) and _unique_index(b))):
            raise ValueError("The row index has duplicate labels. Give the data a unique index.")


def _check_orders(orders, n):
    """All inputs must agree, even when the grouping itself has no labels."""
    for j, order in enumerate(orders):
        for other in orders[:j]:
            _check_order(other, order, n)


def _level_snapshot(levels):
    """Share immutable values with independent array descriptors."""
    out = {}
    for key, values in levels.items():
        a = np.asarray(values)
        out[key] = _copy_labels(a) if a.dtype.hasobject else _immutable(a)
    return out


def _group_labels(levels):
    columns = list(levels.values())
    if len(columns) == 1:
        return columns[0]
    # tolist() turns nanosecond times and durations into integer ticks.
    return list(zip(*(c if c.dtype.kind in "mM" else c.tolist() for c in columns)))


class Groups:
    """The groups of the rows of a design, made by :func:`design_groups`.

    A grouping is the ``n x G`` indicator matrix of its groups, and works as
    that matrix without forming it:

    * ``g @ values``: the value of its group in each row (``values`` has one
      value, or row, per group);
    * ``g.T @ D`` (a :class:`Design`) or ``g.T @ Y`` (an array): the sums of
      the rows of ``D`` or ``Y`` within each group, a ``G x k`` array;
    * ``g1.T @ g2``: the number of rows in each pair of groups, a SciPy
      sparse ``G1 x G2`` matrix (CSR);
    * ``g1.T @ (w * g2)``: the corresponding sparse sums of row weights;
    * ``design_statistic(D, "sum", by=g)``: sums or means (optionally
      weighted) of the columns of a design, a :class:`GroupStatistics`
      with one row per group.

    Attributes
    ----------
    codes : numpy.ndarray
        The group of each row, int32 values ``1..G`` (0 for a row that
        ``levels=`` did not match; such a grouping works with ``g @ values``
        only).
    G : int
        The number of groups.
    levels : dict of numpy.ndarray
        One array per key variable, by name: its value in each group, in
        code order (entry ``l`` is group ``l+1``). ``pandas.DataFrame(g.levels)``
        is a table of the groups.
    counts : numpy.ndarray
        The number of rows in each group.
    n : int
        The number of rows of the design.
    design : Design or None
        The design, or None for a raw matrix or data frame.
    """

    __array_priority__ = 100
    __array_ufunc__ = None
    __pandas_priority__ = 5000

    def __init__(self, codes: np.ndarray, G: int, levels: dict[str, np.ndarray], design: Any):
        from ._design import Design

        # A read-only NumPy view can still have a writable base. Reusable
        # bindings need stable codes even while the core releases the GIL.
        self._codes = _immutable(codes)
        self._counts = None
        self._complete = None
        self.G = int(G)
        self._levels = _level_snapshot(levels)
        self._labels = None
        self._aligned = None
        self.n = int(codes.shape[0])
        self.design = design if isinstance(design, Design) else None
        self._orders = tuple(order.snapshot() for order in _row_orders(design))

    def __getstate__(self):
        return dict(_codes=self._codes, G=self.G, _levels=self._levels, design=self.design, _orders=self._orders)

    def __setstate__(self, state):
        # Old identity tokens lose their connection to separately saved designs.
        orders = state.get("_orders")
        if ("_codes" not in state or "_levels" not in state or orders is None or any(
                o.origin is not None and (type(o.origin) is not bytes or len(o.origin) != 16) for o in orders)):
            raise ValueError("Obsolete grouping layout. Recreate it with design_groups().")
        # Derive counts and completeness from the restored codes. Keep the
        # captured order even if the live design's labels have changed.
        self.__init__(state["_codes"], state["G"], state["_levels"], None)
        self.design = state["design"]
        self._orders = tuple(order.snapshot() for order in orders)

    @property
    def levels(self):
        """The key values in group order, isolated from reusable bindings."""
        return _level_snapshot(self._levels)

    @property
    def codes(self):
        """One-based group numbers, or zero for an unmatched row."""
        return _immutable(self._codes)

    def __repr__(self) -> str:
        return (f"<Groups: {self.G} group{'' if self.G == 1 else 's'} of {', '.join(self._levels)}; "
                f"{self.n} rows>\n{_table(self._levels, self.G)}")

    def __len__(self) -> int:
        return self.n

    @property
    def shape(self) -> tuple[int, int]:
        """The size of the indicator matrix: the number of rows and the number of groups."""
        return (self.n, self.G)

    @property
    def counts(self) -> np.ndarray:
        """The number of rows in each group."""
        return self._sizes().astype(np.intp)

    def _sizes(self):
        if self._counts is None:
            counts = np.bincount(self._codes, minlength=self.G + 1)
            self._complete = counts[0] == 0
            self._counts = counts[1:]
        return self._counts

    @property
    def T(self) -> "GroupsT":
        """The transpose of the indicator matrix: ``g.T @ y`` sums ``y`` within each group."""
        return GroupsT(self)

    # --- internals ----------------------------------------------------

    def _check_design(self, x: Any) -> None:
        self._check_rows(x.n, _row_orders(x))

    def _check_rows(self, n, orders):
        if n != self.n:
            raise ValueError(f"`by` groups {self.n} rows, and the design has {n}.")
        if not orders:  # Positional data cannot displace a known alignment.
            return
        tokens = tuple(order.token for order in orders)
        if tokens == self._aligned:
            return
        _check_orders(self._orders + orders, n)
        if None not in tokens:  # Recheck live indexes on every use.
            self._aligned = tokens

    def _bind(self, n, orders, *, with_labels=True):
        self._check_rows(n, orders)
        codes = self._sum_codes()
        if not with_labels:
            return codes, self.G, None
        if self._labels is None:
            labels = _group_labels(self._levels)
            self._labels = _objects(labels) if isinstance(labels, list) else labels
        # RowProgram copies the labels when exposing a result to the caller.
        return codes, self.G, self._labels

    def _sum_codes(self) -> np.ndarray:
        if self._complete is None:
            self._complete = self._codes.min(initial=1) >= 1
        if not self._complete:
            raise ValueError("The grouping has rows without a group (made with `levels=`): "
                             "it works with `g @ values` only, not with sums or crosstabs.")
        return self._codes

    def __rmul__(self, weights):
        """Weight each row of this indicator for a sparse crosstab."""

        # Check before conversion and carry the labels into the product:
        # only the grouping on the left may know the observation order.
        orders = _row_orders(unwrap(weights))
        if orders:
            self._check_rows(self.n, orders)
        w = as_row_scale(weights, self.n, "The weights")
        if w.shape != (self.n,):
            raise ValueError("Supply one weight per row of the grouping.")
        return WeightedGroups(self, np.ascontiguousarray(w), orders)

    # --- g @ values ---------------------------------------------------

    def __matmul__(self, values: Any) -> np.ndarray:
        """The value of each row's group: ``values[codes - 1]``, for a
        vector or a ``G x k`` matrix of values (NaN for a row without a
        group)."""
        if isinstance(values, (Groups, GroupsT)) or not hasattr(values, "__len__"):
            raise TypeError("`g @ values`: values must be an array with one value (row) per group.")
        v = floats(values, "`values`")
        if v.ndim not in (1, 2) or v.shape[0] != self.G:
            raise ValueError(f"`values` must have one value (row) per group: {self.G}.")
        return _core.group_lookup(np.asfortranarray(v), self._codes)


def _array_totals(y, codes=None, G=1):
    """Checked column totals for raw indicator products and mean denominators."""
    from . import _rows
    from ._design import from_array
    from ._options import n_threads
    from ._plan import primitive_matrices

    matrix = y[:, None] if y.ndim == 1 else y
    n, p = matrix.shape
    groups = () if codes is None else (codes, int(G))
    threads = n_threads()

    # A native matrix needs no conversion. For other layouts or numeric
    # types, convert at most one dense block (or one whole column).
    native = matrix.dtype == np.float64 and matrix.flags.f_contiguous and matrix.flags.aligned
    width = p if native else _core.block_rows(n)

    def total(panel):
        if not native:
            panel = np.require(panel, dtype=np.float64, requirements=("F", "A"))
        result = primitive_matrices((panel,), "transpose", 1.0, threads, groups)
        if result is None:
            result = _rows.crossprod(from_array(panel), np.ones((n, 1)), codes, G).T
        return result.reshape(G, panel.shape[1])

    if not matrix.size:
        out = np.zeros((G, p))
    elif p <= width:
        out = total(matrix)
    else:
        out = np.empty((G, p))
        for j in range(0, p, width):
            out[:, j:j+width] = total(matrix[:, j:j+width])
    if y.ndim == 1:
        out = out[:, 0]
    return out[0] if codes is None else out


class GroupsT:
    """The transpose of a :class:`Groups`: ``g.T @ D``, ``g.T @ Y``, ``g1.T @ g2``."""

    __array_priority__ = 100
    __array_ufunc__ = None
    __pandas_priority__ = 5000

    def __init__(self, g: Groups):
        self.groups = g

    @property
    def T(self) -> Groups:
        return self.groups

    @property
    def shape(self) -> tuple[int, int]:
        return (self.groups.G, self.groups.n)

    def __matmul__(self, other: Any) -> Any:
        from ._design import _LocalMatrix, _group_transpose
        from ._options import n_threads

        g, other = self.groups, unwrap(other)
        weights, orders = None, ()
        if isinstance(other, WeightedGroups):
            other, weights, orders = other.group, other.weights, other.orders
        if isinstance(other, Groups):
            codes, codes2 = g._sum_codes(), other._sum_codes()
            if other.n != g.n:
                raise ValueError(f"The groupings have different numbers of rows: {g.n} and {other.n}.")
            g._check_rows(other.n, other._orders + orders)
            import scipy.sparse

            p, j, x = _core.crosstab(np.ascontiguousarray(codes), g.G, np.ascontiguousarray(codes2), other.G, weights,
                                     n_threads())
            return scipy.sparse.csr_matrix((x, j, p), shape=(g.G, other.G))
        codes = g._sum_codes()
        if isinstance(other, _LocalMatrix):
            g._check_design(other)
            return _group_transpose(other, codes, g.G)
        if isinstance(other, GroupsT):
            raise TypeError("Use `g1.T @ g2`: the product of two transposed groupings is not defined.")
        from ._remote import RemoteDesign
        from ._remote_groups import RemoteGroups

        if isinstance(other, (RemoteDesign, RemoteGroups)):
            raise TypeError("The grouping was made on an in-memory design: make it with design_groups() on the "
                            "remote design.")
        # Plain numeric arrays can convert to doubles one panel at a time.
        y = other if type(other) is np.ndarray and _is_operand(other) else floats(other, "`Y`")
        if y.ndim not in (1, 2) or y.shape[0] != g.n:
            raise length_error("`Y` must have one row", g.n, y)
        g._check_rows(y.shape[0], _row_orders(other))
        return _array_totals(y, codes, g.G)


def design_groups(x: Any, key: Any, levels: Any = None, *, lazy: bool | None = None) -> Groups:
    """The groups of the rows of a design, from the variables of a key.

    Parameters
    ----------
    x
        A two-dimensional NumPy array, a data frame, a :class:`Design`
        (a row scale, ``s * D``, is ignored), or a :class:`RemoteDesign`.
        For a remote design, ``key`` is the name of one column of its
        table and the result a :class:`RemoteGroups`, whose levels are read
        once on first use. Missing keys raise an error when used.
    key
        One or more variables whose combinations of values are the groups. A
        string, or a list of strings, names variables of the data of the
        design, in its formula or not, and takes them on the rows of the design:
        ``"firm"``, ``["firm", "year"]``. Or their values, one per
        row of ``x``: an array or a pandas (or polars) Series, a DataFrame, a
        dict of such columns, or a list of them. The labels of the rows go
        in an array or a Series, as a list of strings holds names.
    lazy
        By default, defer reading levels and counts until needed. False reads
        and validates them immediately. With True, keep sums and means on a remote grouping in SQL. For
        example, use ``g = XtX.design_groups(D, "firm", lazy=True)``, then
        ``s = g.T @ Z``. Both ``s.T @ s`` and ``g @ (s / g.counts[:, None])``
        use grouped subqueries. With a grouped matrix, ``s.sum(axis=0)`` reads
        just the totals. ``s.crossprod(columns=[1, 2], normalize=0)`` computes
        the self-product after dividing columns 1 and 2 by the square root
        of column 0. Invalid divisors cause the calculation to finish in
        NumPy. Indexing or ``np.asarray(s)`` reads the values.
        Keep the source unchanged. In memory this option has no effect.
    levels
        None, or the ``levels`` of a grouping made before (a dict or a data
        frame, with one column per key variable): the rows are then coded against those
        levels, as new data against the levels of a fit, instead of the
        levels that occur in ``x``. Rows whose key is missing or not among
        ``levels`` get the code 0 (no error): such a grouping works with
        ``g @ values`` (NaN for those rows), not with sums or crosstabs.

    Returns
    -------
    Groups
        With ``codes`` (int32, ``1..G``), ``G``, ``levels``, ``n`` and
        ``design``.

    Notes
    -----
    A grouping can be reused in ordinary and prepared operations. Known
    row selections and indexes must agree, including the index of each
    explicit key column. With unlabeled inputs such as NumPy arrays,
    supply values in the same row order. Local groups retain their codes
    and level order. Rebinding to the same owned rows can reuse the last
    alignment check. Live observation labels are checked on each use.
    Custom key values and row labels must preserve equality and hashes
    when copied.

    The groups are the combinations of key values that occur, sorted by the
    first key variable, then the second, and so on: numbers in increasing
    order, strings in the C locale (byte order: upper case before lower
    case), ``False`` before ``True`` (logical keys give integer levels 0
    and 1), and pandas categoricals in the order of their categories (only
    the categories that occur are levels). A missing key value is an error.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2, 3, 4], "firm": ["b", "a", "b", "a"]})
    >>> D = model_matrix("~ 1", d, materializer=XtX.FormulaicMaterializer)
    >>> g = XtX.design_groups(D, "firm")  # or d["firm"]
    >>> g.codes
    array([2, 1, 2, 1], dtype=int32)
    >>> g.T @ np.array([1.0, 2, 3, 4])
    array([6., 4.])

    On a remote design, the key is a column of the table; the grouping is
    reused by later operations without reading the levels again:

    >>> import duckdb
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> R = model_matrix("~ 1", con, materializer=XtX.FormulaicMaterializer,
    ...                 materializer_params={"table": "d"})
    >>> gr = XtX.design_groups(R, "firm")
    >>> gr.levels["firm"].tolist()
    ['a', 'b']
    >>> gr.T @ "y"
    array([6., 4.])
    >>> XtX.design_statistic(R, "mean", by=gr).values
    array([[1.],
           [1.]])
    """
    x = unwrap(x)
    from ._design import _LocalMatrix
    from ._remote import RemoteDesign

    if isinstance(x, RemoteDesign):
        from ._remote_groups import remote_groups

        return remote_groups(x, key, levels, lazy=lazy)
    design = isinstance(x, _LocalMatrix)
    if design:
        n = x.n
    elif (isinstance(x, np.ndarray) and x.ndim == 2) or (
            hasattr(x, "columns") and hasattr(x, "shape")
            and (hasattr(x, "iloc") or hasattr(x, "get_column") or hasattr(x, "column_names"))):
        n = x.shape[0]
    else:
        raise TypeError("`x` must be a design, a two-dimensional NumPy array or a data frame.")
    if isinstance(key, str):
        key = [key]
    if isinstance(key, (list, tuple)) and key and all(isinstance(k, str) for k in key):  # (names, as in R)
        if design:
            key = {k: _variable(x, k, "key") for k in key}
        else:
            names = getattr(x, "columns", ())
            if hasattr(x, "column_names") and not hasattr(x, "iloc"):
                names = x.column_names
            for k in key:
                if k not in names:
                    raise ValueError(f"`key`: `{k}` is not a column of `x`.")
            key = {k: x[k] for k in key}
    names, cols, keys = _key_parts(key, n, _row_orders(x))
    if levels is not None:
        g = _matched(x, names, cols, levels)
    else:
        codes, G, values, counts = _partition(names, cols)
        g = Groups(codes, G, dict(zip(names, values)), x)
        g._counts, g._complete = counts, True
    # An indexed key may be the only source of row labels for a raw matrix.
    if keys and not any(order.index is not None for order in g._orders):
        g._orders += (keys[0].snapshot(),)
    return g


def _comparable(a: Any, b: Any) -> tuple[Any, Any]:
    """The values of a key variable and those of its levels, as the core compares them: numbers with numbers, times
    with times, and any other as Python compares them, by their codes in the same dictionary."""
    a, b = (v.values() if isinstance(v, _Coded) else np.asarray(v) for v in (a, b))
    if a.dtype.kind in "biuf" and b.dtype.kind in "biuf":
        return a, b
    if a.dtype.kind == b.dtype.kind and a.dtype.kind in "mM":
        unit = np.promote_types(a.dtype, b.dtype)
        return a.astype(unit), b.astype(unit)
    at = {v: k for k, v in enumerate(dict.fromkeys(v for v in b.tolist() if not _is_missing(v)), 1)}
    return tuple((np.fromiter((at.get(v, 0) for v in c.tolist()), dtype=np.int32, count=len(c)), len(at)) for c in (a, b))


def _matched(D: Any, names: list[str], cols: list[Any], levels: Any) -> Groups:
    """The rows of D coded against given levels (code 0 when not among them)."""
    wrong = ValueError("`levels` must be the `levels` of a grouping: one column per key variable "
                       f"({len(cols)}), all of the same length.")
    if not isinstance(levels, dict) and not hasattr(levels, "columns"):
        raise wrong
    try:
        G = len(next(iter(levels.values()))) if isinstance(levels, dict) else len(levels)
        lnames, lcols, _ = _key_parts(levels, G)
    except (StopIteration, ValueError):
        raise wrong from None
    if len(lcols) != len(cols):
        raise wrong
    rows, known = zip(*map(_comparable, cols, lcols))
    codes, problem = _core.key_match(list(rows), list(known))
    if problem:
        raise ValueError("`levels` must have no missing values and no repeated rows.")
    return Groups(codes, G, {nm: _level_values(c) for nm, c in zip(lnames, lcols)}, D)


def _level_values(c: Any) -> np.ndarray:
    return c.values() if isinstance(c, _Coded) else np.asarray(c)


# ----------------------------------------------------------------------
# Results with one row per group
# ----------------------------------------------------------------------


def _table(levels: dict[str, np.ndarray], G: int, columns: Any = (), values: Any = None) -> str:
    """The first groups as text: their levels, then the values."""
    k = min(G, 6)
    cells = [[str(nm), *(str(v) for v in np.asarray(lv[:k]).tolist())] for nm, lv in levels.items()]
    cells += [[nm, *(f"{v:.6g}" for v in values[:k, j])] for j, nm in enumerate(columns[:6])]
    widths = [max(map(len, c)) for c in cells]
    lines = ["  " + "  ".join(c[i].rjust(w) for c, w in zip(cells, widths)) for i in range(k + 1)]
    return "\n".join(lines) + (f"\n  ... ({G - 6} more)" if G > 6 else "")


class GroupStatistics:
    """One row of values per group, from :func:`design_statistic` with ``by=``.

    ``np.asarray(s)`` is the ``G x p`` matrix of values, and ``s[column]`` one of its columns.
    ``pandas.DataFrame(s.to_numpy(), columns=s.columns, index=s.index)`` is a labeled table.

    Attributes
    ----------
    values : numpy.ndarray or lazy remote result
        The ``G x p`` matrix. For lazy remote groups, ``s.to_numpy()`` reads its values.
    columns : list of str
        The names of its columns, those of the design.
    levels : dict of numpy.ndarray
        The group of each row: one array per key variable (``"by"`` for an unnamed one).
    index : numpy.ndarray or list of tuple
        The group of each row: its label, or the tuple of its labels for several key variables.
    """

    def __init__(self, values: np.ndarray, columns: list[str], levels: dict[str, np.ndarray] | Groups | None):
        self.values = values
        self.columns = list(columns)
        # A grouping already owns a detached snapshot. Keep just the keys,
        # never its membership or design. Numeric consumers need no copy.
        self._shared_levels = isinstance(levels, Groups)
        self._levels = levels._levels if self._shared_levels else levels

    @property
    def levels(self):
        """The group of each row: one array per key variable (``"by"`` for an unnamed one)."""
        if self._shared_levels:
            self._levels = _level_snapshot(self._levels)
            self._shared_levels = False
        return self.values.g.levels if self._levels is None else self._levels

    @property
    def index(self) -> Any:
        """The group of each row: its label, or the tuple of its labels for several key variables."""
        return _group_labels(self.levels)

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    def __len__(self) -> int:
        return len(self.values)

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self.values)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.array(self.values, dtype=dtype, copy=copy)

    def __getitem__(self, column: str) -> np.ndarray:
        if not isinstance(column, str):
            raise TypeError("Select a column by its name; use `.values` for rows and positions.")
        if self.columns.count(column) != 1:
            raise KeyError(column)
        return self.values[:, self.columns.index(column)]

    def __repr__(self) -> str:
        G, p = self.shape
        more = f" (first 6 of {p} columns)" if p > 6 else ""
        return f"<GroupStatistics: {G} x {p}>{more}\n{_table(self.levels, G, self.columns, self.to_numpy())}"


def _group_diagnostic(g, stat, h, weights):
    from ._remote_groups import RemoteGroups, _remote_group_diagnostic

    allowed = ("counts", "nested", "balanced", "singletons", "min_size", "max_size", "occupied", "components")
    if stat not in allowed:
        raise ValueError(f"For a grouping `stat` must be one of {allowed}.")
    if weights is not None:
        raise ValueError("Grouping diagnostics do not use weights.")
    if stat == "counts" and h is not None:
        raise ValueError("Use `counts` without `by`.")
    if (h is not None or stat in ("nested", "components")) and not isinstance(h, type(g)):
        raise TypeError("`by` must be a grouping on the same backend.")
    if isinstance(g, RemoteGroups):
        if stat == "counts":
            return g._metadata[1].copy()
        return _remote_group_diagnostic(g, stat, h)
    a = g._sum_codes()
    if h is None:
        counts = g.counts
        if stat == "counts":
            return counts
        cells = counts[counts > 0]
    else:
        if g.n != h.n:
            raise ValueError("The groupings have different numbers of rows.")
        g._check_rows(h.n, h._orders)
        b = h._sum_codes()
        if stat == "nested":
            return _core.group_nested(b, a, g.G)
        from ._options import n_threads

        p, j, cells = _core.crosstab(a, g.G, b, h.G, None, n_threads())
        if stat == "components":
            i = np.repeat(np.arange(g.G), np.diff(p))
            # Matched groupings can include unused levels. Ignore isolated vertices.
            return _components(i, j, g.G, h.G) - np.count_nonzero(g.counts == 0) - np.count_nonzero(h.counts == 0)
        if stat == "balanced" and len(cells) != np.count_nonzero(g.counts) * np.count_nonzero(h.counts):
            return False
    return _group_sizes(cells)[stat]


def _group_sizes(n):
    lo = int(n.min()) if len(n) else 0
    hi = int(n.max()) if len(n) else 0
    return dict(occupied=len(n), singletons=np.count_nonzero(n == 1), min_size=lo, max_size=hi, balanced=lo == hi)


def _components(i, j, ng, nh):
    """Connected components of the bipartite graph with zero-based edge endpoints."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    edges = csr_matrix((np.ones(len(i), dtype=bool), (i, j + ng)), shape=(ng + nh, ng + nh))
    return connected_components(edges, directed=False, return_labels=False)
