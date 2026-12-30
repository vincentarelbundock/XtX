"""Groupings of the rows of a design (a port of r/R/groups_public.R).

A :class:`Groups` gives each row of a design the number of its group, from
the values of one or more key variables: int32 codes ``1..G``, one per level
of the key. Grouped sums, lookups of a value per group and crosstabs work
from the codes with the kernels of the C core (core/groups.c), without
forming the ``n x G`` indicator matrix.
"""

from __future__ import annotations

from ._graph import record

from typing import Any

import numpy as np

from ._numpy import as_row_scale, floats, length_error, unwrap
from . import _core
from ._optional import F, pd

# Integer keys whose range is at most this many values are coded by direct
# indexing (levels sorted for free); wider ones by hashing, sorted after.
_MAXRANGE = 1e6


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
    present = np.array([x is not None for x in a.tolist()], dtype=bool)
    codes = np.full(len(a), -1, dtype=np.int32)
    c, _, levels = factorize(a[present], "", sort=False)
    codes[present] = c - 1
    return _Coded(codes, levels)


def _objects(x: Any) -> np.ndarray:
    return np.fromiter(x, dtype=object, count=len(x))


def _compress(codes: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray]:
    """Renumber codes 0..G-1 (or -1) to the levels that occur, in order.
    Returns the new codes (1-based int32) and the old index of each level."""
    present = np.bincount(codes[codes >= 0], minlength=G) > 0
    new = np.cumsum(present).astype(np.int32)
    return np.ascontiguousarray(new[codes]), np.flatnonzero(present)


def _code_variable(v: Any, name: str) -> tuple[np.ndarray, int, np.ndarray]:
    """Codes (int32, 1..G, sorted level order), G and the levels (in code
    order) of one key variable. Raises on missing values."""
    if isinstance(v, _Coded):
        if (v.codes < 0).any():
            raise ValueError(_na_msg(name))
        c, keep = _compress(v.codes, len(v.categories))
        return c, len(keep), v.categories[keep]
    a = np.asarray(v)
    if a.ndim != 1:
        raise ValueError(f"`key`: variable `{name}` must be a vector.")
    try:
        return factorize(a, _na_msg(name))
    except TypeError as e:
        raise ValueError(f"`key`: variable `{name}` has values that cannot be ordered.") from e


def factorize(a: np.ndarray, missing: str, sort: bool = True) -> tuple[np.ndarray, int, np.ndarray]:
    """The codes (int32, 1..G) of the values of a vector, G and the levels,
    sorted (numbers before strings) or in order of first appearance. A
    missing value is an error, `missing`. Booleans give integer levels."""
    kind = a.dtype.kind
    if kind in "mM":
        if np.isnat(a).any():
            raise ValueError(missing)
        codes, G, levels = _factorize_numbers(a.astype(np.int64), missing)
        levels = levels.astype(a.dtype)
    elif kind in "biuf":
        codes, G, levels = _factorize_numbers(a.astype(np.int32) if kind == "b" else a, missing)
    else:
        return _factorize_objects(a, missing, sort)
    if sort or G == 0:
        return codes, G, levels
    first = np.empty(G, dtype=np.intp)
    first[codes[::-1] - 1] = np.arange(len(codes) - 1, -1, -1)  # (the last assignment, the first row, stays)
    order = np.argsort(first)
    rank = np.empty(G, dtype=np.int32)
    rank[order] = np.arange(1, G + 1, dtype=np.int32)
    return rank[codes - 1], G, levels[order]


def _factorize_numbers(a: np.ndarray, missing: str) -> tuple[np.ndarray, int, np.ndarray]:
    if not a.size:
        return np.zeros(0, dtype=np.int32), 0, a
    src = a
    if a.dtype.kind in "iu" and a.dtype.itemsize >= 4 and a.size:
        # The core codes integers of up to 32 bits, and reads INT_MIN, a valid value here, as missing.
        # Wider integers are hashed as doubles, which hold those up to 2^53 exactly; beyond, they are sorted.
        info, low, high = np.iinfo(np.int32), int(a.min()), int(a.max())
        if info.min < low and high <= info.max:
            src = a.astype(np.int32)
        elif -(2**53) <= low and high <= 2**53:
            src = a.astype(np.float64)
        else:
            levels, codes = np.unique(a, return_inverse=True)
            return np.ascontiguousarray(codes.reshape(-1) + 1, dtype=np.int32), len(levels), levels
    res = _core.group_code(np.ascontiguousarray(src), _MAXRANGE)
    if res is None:
        raise ValueError(missing)
    codes, G, vals, _cnt, hashed = res
    if hashed:  # levels in order of first appearance: sort them
        order = np.argsort(vals, kind="stable")
        rank = np.empty(G, dtype=np.int32)
        rank[order] = np.arange(1, G + 1, dtype=np.int32)
        codes = rank[codes - 1]
        vals = vals[order]
    return np.ascontiguousarray(codes, dtype=np.int32), int(G), vals.astype(a.dtype)


def _factorize_objects(a: np.ndarray, missing: str, sort: bool) -> tuple[np.ndarray, int, np.ndarray]:
    values = a.tolist()
    levels = list(dict.fromkeys(values))
    if any(map(_is_missing, levels)):
        raise ValueError(missing)
    if sort:
        levels = _sorted(levels)
    code = {v: k for k, v in enumerate(levels, 1)}
    codes = np.fromiter(map(code.__getitem__, values), dtype=np.int32, count=len(values))
    return codes, len(levels), _objects(levels) if a.dtype.kind == "O" else np.asarray(levels, dtype=a.dtype)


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
        raise ValueError(f"`{what}`: this design has no data where `{name}` could be found (it was built from a matrix "
                         "or blocks): pass the values, one per row.")
    data, kept, _ = x._src
    if not hasattr(data, "iloc"):  # (polars and pyarrow)
        import narwhals as nw

        data = nw.from_native(data, eager_only=True)
    if name not in data.columns:
        raise ValueError(f"`{what}`: `{name}` is not a variable of the data of the design.")
    return F._take(data[name], kept)


def _by_codes(by: Any, x: Any) -> tuple[np.ndarray, int, np.ndarray]:
    """The groups of the rows of `x`, by labels or by the name of a variable of its data: codes, their number and
    the labels."""
    v, n = _level_values(_values(_variable(x, by, "by") if isinstance(by, str) else by)), x.n
    if v.shape != (n,):
        raise length_error("`by` must have one value", n, v, '`by="name"`')
    codes, G, labels = factorize(v, _na_msg("by"))
    return codes, G, labels.astype(bool) if v.dtype.kind == "b" else labels


def _na_msg(name: str) -> str:
    return (f"The grouping variable `{name}` has missing values: every row of the design needs a group. Select the rows "
            "with a group first (in memory, a design of those rows, or `D[mask]`; for a table, a view with "
            f"`WHERE {name} IS NOT NULL`).")


def _key_name(k: Any, default: str) -> str:
    """The name of a key variable that has one (an unnamed polars Series has "")."""
    name = getattr(k, "name", None)
    return default if name is None or name == "" else str(name)


def _key_parts(key: Any, n: int) -> tuple[list[str], list[Any]]:
    """The names and values of the key variables."""
    if hasattr(key, "iloc") and hasattr(key, "columns"):  # pandas (by position: labels may repeat)
        names, cols = [str(c) for c in key.columns], [_values(key.iloc[:, j]) for j in range(key.shape[1])]
    elif hasattr(key, "columns") and hasattr(key, "get_column"):  # polars DataFrame
        names, cols = [str(c) for c in key.columns], [_values(key[c]) for c in key.columns]
    elif isinstance(key, dict):
        names, cols = [str(k) for k in key], [_values(v) for v in key.values()]
    elif isinstance(key, (list, tuple)) and len(key) and all(
            isinstance(k, (np.ndarray, list, tuple)) or hasattr(k, "to_numpy") or hasattr(k, "categories")
            for k in key) and not np.isscalar(key[0]):
        cols = [_values(k) for k in key]
        names = [_key_name(k, f"key{j + 1}") for j, k in enumerate(key)]
    else:
        names = [_key_name(key, "key")]
        cols = [_values(key)]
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
            raise length_error(f"`key`: variable `{nm}` must have one value", n, _level_values(c), '`key="name"`')
    return names, cols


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
    design : Design
        The design.
    """

    __array_priority__ = 100
    __array_ufunc__ = None
    __pandas_priority__ = 5000

    def __init__(self, codes: np.ndarray, G: int, levels: dict[str, np.ndarray], design: Any):
        self.codes = codes
        self.G = int(G)
        self.levels = levels
        self.n = int(codes.shape[0])
        self.design = design

    def __repr__(self) -> str:
        return (f"<Groups: {self.G} group{'' if self.G == 1 else 's'} of {', '.join(self.levels)}; "
                f"{self.n} rows>\n{_table(self.levels, self.G)}")

    def __len__(self) -> int:
        return self.n

    @property
    def shape(self) -> tuple[int, int]:
        """The size of the indicator matrix: the number of rows and the number of groups."""
        return (self.n, self.G)

    @property
    def counts(self) -> np.ndarray:
        """The number of rows in each group."""
        return np.bincount(self.codes, minlength=self.G + 1)[1:]

    @property
    def T(self) -> "GroupsT":
        """The transpose of the indicator matrix: ``g.T @ y`` sums ``y`` within each group."""
        return GroupsT(self)

    # --- internals ----------------------------------------------------

    def _check_design(self, x: Any) -> None:
        if x.n != self.n:
            raise ValueError(f"`by` groups {self.n} rows, and the design has {x.n}.")

    def _sum_codes(self) -> np.ndarray:
        if (self.codes < 1).any():
            raise ValueError("The grouping has rows without a group (made with `levels=`): "
                             "it works with `g @ values` only, not with sums or crosstabs.")
        return self.codes

    def __rmul__(self, weights):
        """Weight each row of this indicator for a sparse crosstab."""
        from ._sparse import WeightedGroups

        w = as_row_scale(weights, self.n, "The weights")
        if w.shape != (self.n,):
            raise ValueError("Supply one weight per row of the grouping.")
        return WeightedGroups(self, np.ascontiguousarray(w))

    # --- g @ values ---------------------------------------------------

    @record
    def __matmul__(self, values: Any) -> np.ndarray:
        """The value of each row's group: ``values[codes - 1]``, for a
        vector or a ``G x k`` matrix of values (NaN for a row without a
        group)."""
        if isinstance(values, (Groups, GroupsT)) or not hasattr(values, "__len__"):
            raise TypeError("`g @ values`: values must be an array with one value (row) per group.")
        v = floats(values, "`values`")
        if v.ndim not in (1, 2) or v.shape[0] != self.G:
            raise ValueError(f"`values` must have one value (row) per group: {self.G}.")
        return _core.group_lookup(np.asfortranarray(v), np.ascontiguousarray(self.codes))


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

    @record
    def __matmul__(self, other: Any) -> Any:
        from ._design import Design, _group_sums
        from ._options import n_threads
        from ._sparse import WeightedGroups

        g, other = self.groups, unwrap(other)
        weights = None
        if isinstance(other, WeightedGroups):
            other, weights = other.group, other.weights
        if isinstance(other, Groups):
            codes, codes2 = g._sum_codes(), other._sum_codes()
            if other.n != g.n:
                raise ValueError(f"The groupings have different numbers of rows: {g.n} and {other.n}.")
            import scipy.sparse

            p, j, x = _core.crosstab(np.ascontiguousarray(codes), g.G, np.ascontiguousarray(codes2), other.G, weights,
                                     n_threads())
            return scipy.sparse.csr_matrix((x, j, p), shape=(g.G, other.G))
        codes = g._sum_codes()
        if isinstance(other, Design) or hasattr(other, "_group_sums"):
            g._check_design(other)
            return _group_sums(other, codes, g.G, None)
        if isinstance(other, GroupsT):
            raise TypeError("Use `g1.T @ g2`: the product of two transposed groupings is not defined.")
        from ._remote import RemoteDesign
        from ._remote_groups import RemoteGroups

        if isinstance(other, (RemoteDesign, RemoteGroups)):
            raise TypeError("The grouping was made on an in-memory design: make it with design_groups() on the "
                            "remote design.")
        y = floats(other, "`Y`")
        if y.ndim not in (1, 2) or y.shape[0] != g.n:
            raise length_error("`Y` must have one row", g.n, y)
        return _core.group_sum(np.ascontiguousarray(codes), g.G, y, n_threads())


def design_groups(x: Any, key: Any, levels: Any = None, *, lazy: bool | None = None) -> Groups:
    """The groups of the rows of a design, from the variables of a key.

    Parameters
    ----------
    x
        A :class:`Design` (a row scale, ``s * D``, is ignored), or a
        :class:`RemoteDesign`: then ``key`` is the name of one column of its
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
        use grouped subqueries. Indexing or ``np.asarray(s)`` reads the values.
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
    from ._design import Design
    from ._remote import RemoteDesign

    if isinstance(x, RemoteDesign):
        from ._remote_groups import remote_groups

        return remote_groups(x, key, levels, lazy=lazy)
    if not isinstance(x, Design):
        raise TypeError("`x` must be a design.")
    if isinstance(key, str):
        key = [key]
    if isinstance(key, (list, tuple)) and key and all(isinstance(k, str) for k in key):  # (names, as in R)
        key = {k: _variable(x, k, "key") for k in key}
    names, cols = _key_parts(key, x.n)
    if levels is not None:
        return _matched(x, names, cols, levels)
    codes, G, first, lv = None, 0, None, []
    for nm, c in zip(names, cols):
        cj, Gj, vj = _code_variable(c, nm)
        lv.append((cj, vj))
        if codes is None:
            codes, G = cj, Gj
        else:  # combined codes, in lexicographic order of the pairs
            codes, G, first, _cnt = _core.group_code_pair(codes, G, cj, Gj)
    # the level of each variable in each group, from the first row of the group
    rows = None if first is None else np.asarray(first, dtype=np.intp) - 1
    data = {nm: vj[np.arange(G) if rows is None else cj[rows] - 1] for nm, (cj, vj) in zip(names, lv)}
    return Groups(np.ascontiguousarray(codes, dtype=np.int32), G, data, x)


def _plain(v: Any) -> np.ndarray:
    a = v.values() if isinstance(v, _Coded) else np.asarray(v)
    return a.astype(np.int64) if a.dtype.kind == "b" else a


def _find(levels: np.ndarray, a: np.ndarray) -> np.ndarray:
    """The position of each value of `a` among distinct levels, sorted when they are numbers, or -1."""
    kinds = levels.dtype.kind, a.dtype.kind
    if not len(levels):
        return np.full(len(a), -1, dtype=np.int64)
    if kinds in (("i", "i"), ("u", "u"), ("f", "f"), ("M", "M"), ("m", "m")):
        pos = np.minimum(np.searchsorted(levels, a), len(levels) - 1)
        return np.where(levels[pos] == a, pos, -1)
    at = {v: k for k, v in enumerate(levels.tolist())}  # (exact between integers and floats)
    return np.fromiter((at.get(v, -1) for v in a.tolist()), dtype=np.int64, count=len(a))


def _matched(D: Any, names: list[str], cols: list[Any], levels: Any) -> Groups:
    """The rows of D coded against given levels (code 0 when not among them)."""
    wrong = ValueError("`levels` must be the `levels` of a grouping: one column per key variable "
                       f"({len(cols)}), all of the same length.")
    if not isinstance(levels, dict) and not hasattr(levels, "columns"):
        raise wrong
    try:
        G = len(next(iter(levels.values()))) if isinstance(levels, dict) else len(levels)
        lnames, lcols = _key_parts(levels, G)
    except (StopIteration, ValueError):
        raise wrong from None
    if len(lcols) != len(cols):
        raise wrong
    bad = "`levels` must have no missing values and no repeated rows."
    # Code the pairs of (values of the first variables, value of the next), among those of the levels.
    of_level, of_row = np.zeros(G, dtype=np.int64), np.zeros(D.n, dtype=np.int64)
    for lc, c in zip(map(_plain, lcols), map(_plain, cols)):
        codes, K, distinct = factorize(lc, bad, sort=lc.dtype.kind in "iufmM")
        at = _find(distinct, c)
        pairs, of_level = np.unique(of_level * K + codes - 1, return_inverse=True)
        of_row = _find(pairs, np.where((of_row < 0) | (at < 0), -1, of_row * K + at))
    if len(np.unique(of_level)) < G:
        raise ValueError(bad)
    position = np.zeros(G + 1, dtype=np.int32)  # (the last entry, 0, is for rows that are not found: -1)
    position[of_level] = np.arange(1, G + 1, dtype=np.int32)
    return Groups(position[of_row], G, {nm: _level_values(c) for nm, c in zip(lnames, lcols)}, D)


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
    ``pandas.DataFrame(s.values, columns=s.columns, index=s.index)`` is a labeled table.

    Attributes
    ----------
    values : numpy.ndarray
        The ``G x p`` matrix.
    columns : list of str
        The names of its columns, those of the design.
    levels : dict of numpy.ndarray
        The group of each row: one array per key variable (``"by"`` for an unnamed one).
    index : numpy.ndarray or list of tuple
        The group of each row: its label, or the tuple of its labels for several key variables.
    """

    def __init__(self, values: np.ndarray, columns: list[str], levels: dict[str, np.ndarray] | None):
        self.values = values
        self.columns = list(columns)
        self._levels = levels

    @property
    def levels(self):
        """The group of each row: one array per key variable (``"by"`` for an unnamed one)."""
        return self.values.g.levels if self._levels is None else self._levels

    @property
    def index(self) -> Any:
        """The group of each row: its label, or the tuple of its labels for several key variables."""
        columns = list(self.levels.values())
        return columns[0] if len(columns) == 1 else list(zip(*(c.tolist() for c in columns)))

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
