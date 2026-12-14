"""Groupings of the rows of a design (a port of r/R/groups_public.R).

A :class:`Groups` gives each row of a design the number of its group, from
the values of one or more key variables: int32 codes ``1..G``, one per level
of the key. Grouped sums, lookups of a value per group and crosstabs work
from the codes with the kernels of the C core (core/groups.c), without
forming the ``n x G`` indicator matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import _core
from ._pandas import to_pandas

# Integer keys whose range is at most this many values are coded by direct
# indexing (levels sorted for free); wider ones by hashing, sorted after.
_MAXRANGE = 1e6


def _values(v: Any) -> Any:
    """A key variable as a pandas Series, Categorical or numpy array."""
    if isinstance(v, (pd.Series, pd.Index)):
        return v.array if isinstance(v.dtype, pd.CategoricalDtype) else v.to_numpy()
    if isinstance(v, pd.Categorical):
        return v
    if hasattr(v, "to_pandas"):  # polars / pyarrow
        return _values(to_pandas(v))
    if hasattr(v, "to_numpy") and not isinstance(v, np.ndarray):
        return v.to_numpy()
    # NumPy can promote mixed labels to strings (even NaN becomes "nan")
    # or round large integers to floats before we have assigned codes.
    if isinstance(v, (list, tuple)) and v and any(type(x) is not type(v[0]) for x in v):
        return np.asarray(v, dtype=object)
    return np.asarray(v)


def _compress(codes: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray]:
    """Renumber codes 0..G-1 (or -1) to the levels that occur, in order.
    Returns the new codes (1-based int32) and the old index of each level."""
    present = np.bincount(codes[codes >= 0], minlength=G) > 0
    new = np.cumsum(present).astype(np.int32)
    return np.ascontiguousarray(new[codes]), np.flatnonzero(present)


def _code_variable(v: Any, name: str) -> tuple[np.ndarray, int, Any]:
    """Codes (int32, 1..G, sorted level order), G and the levels (an array
    or Categorical, in code order) of one key variable. Raises on missing
    values."""
    if isinstance(v, pd.Categorical):
        codes = np.asarray(v.codes)
        if (codes < 0).any():
            raise ValueError(_na_msg(name))
        c, keep = _compress(codes, len(v.categories))
        levels = pd.Categorical.from_codes(np.arange(len(keep)), dtype=pd.CategoricalDtype(
            v.categories[keep], ordered=v.ordered))
        return c, len(keep), levels
    a = np.asarray(v)
    if a.ndim != 1:
        raise ValueError(f"`key`: variable `{name}` must be a vector.")
    kind = a.dtype.kind
    # the core's coding: floats, booleans and integers of up to 32 bits
    # (wider integers are factorized exactly below, as are int32 keys holding
    # INT_MIN, a valid value here but the core's missing integer)
    small_int = (kind == "i" and a.dtype.itemsize < 4) or (kind == "u" and a.dtype.itemsize < 4)
    int32 = kind == "i" and a.dtype.itemsize == 4 and not (a.size and a.min() == np.iinfo(np.int32).min)
    if kind == "f" or kind == "b" or small_int or int32:
        src = a.astype(np.int32) if kind == "b" else a  # logical keys give integer levels 0 and 1
        res = _core.group_code(src, _MAXRANGE)
        if res is None:
            raise ValueError(_na_msg(name))
        codes, G, vals, _cnt, hashed = res
        if hashed:  # levels in order of first appearance: sort them
            order = np.argsort(vals, kind="stable")
            rank = np.empty(G, dtype=np.int32)
            rank[order] = np.arange(1, G + 1, dtype=np.int32)
            codes = rank[codes - 1]
            vals = vals[order]
        return np.ascontiguousarray(codes, dtype=np.int32), int(G), vals.astype(src.dtype)
    try:
        return _factorize(a, _na_msg(name))
    except TypeError as e:
        raise ValueError(f"`key`: variable `{name}` has values that cannot be ordered.") from e


def _factorize(values: np.ndarray, missing: str) -> tuple[np.ndarray, int, np.ndarray]:
    """Sorted levels and one-based codes. Pandas sorts numbers before strings."""
    codes, uniques = pd.factorize(values, sort=True, use_na_sentinel=True)
    if (codes < 0).any():
        raise ValueError(missing)
    return np.ascontiguousarray(codes.astype(np.int32) + 1), len(uniques), uniques


def _by_codes(by: Any, n: int) -> tuple[np.ndarray, int, np.ndarray]:
    """A vector of labels passed directly to crossprod or design_statistic."""
    v = np.asarray(_values(by))
    if v.shape != (n,):
        raise ValueError(f"`by` must have one value per row of the design ({n}).")
    return _factorize(v, "`by` has missing values.")


def _na_msg(name: str) -> str:
    return (f"`key` has missing values (variable `{name}`): every row of the design needs a group. "
            "Select the rows with a key first (design_matrix() of those rows, or `D[mask]`).")


def _key_name(k: Any, default: str) -> str:
    """The name of a key variable: a pandas Series' name, or a polars (or
    narwhals) Series' name when it has one (an unnamed polars Series has "")."""
    if isinstance(k, pd.Series):
        return default if k.name is None else str(k.name)
    if isinstance(k, (np.ndarray, pd.Index, pd.Categorical, list, tuple)):
        return default
    name = getattr(k, "name", None)
    return name if isinstance(name, str) and name else default


def _key_parts(key: Any, n: int) -> tuple[list[str], list[Any]]:
    """The names and values of the key variables."""
    if isinstance(key, pd.DataFrame):  # (by position: labels may repeat)
        names, cols = [str(c) for c in key.columns], [_values(key.iloc[:, j]) for j in range(key.shape[1])]
    elif hasattr(key, "columns") and hasattr(key, "get_column"):  # polars DataFrame
        names, cols = [str(c) for c in key.columns], [_values(key[c]) for c in key.columns]
    elif isinstance(key, dict):
        names, cols = [str(k) for k in key], [_values(v) for v in key.values()]
    elif isinstance(key, (list, tuple)) and len(key) and all(
            isinstance(k, (pd.Series, pd.Categorical, np.ndarray, list, tuple)) or hasattr(k, "to_numpy")
            for k in key) and not np.isscalar(key[0]):
        cols = [_values(k) for k in key]
        names = [_key_name(k, f"key{j + 1}") for j, k in enumerate(key)]
    else:
        if isinstance(key, str):
            raise ValueError("`key` must be values, one per row of the design: a design in Python keeps no "
                             "named variables, so pass the values (for instance `df['firm']`).")
        if isinstance(key, (list, tuple)) and key and all(isinstance(k, str) for k in key) and len(key) != n:
            raise ValueError("`key` must be values, one per row of the design: a design in Python keeps no "
                             "named variables, so names cannot be looked up.")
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
            raise ValueError(f"`key`: variable `{nm}` must have one value per row of the design ({n}).")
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
    * ``design_statistic(D, "sum", by=g)``: sums or means (optionally
      weighted) of the columns of a design, as a data frame.

    Attributes
    ----------
    codes : numpy.ndarray
        The group of each row, int32 values ``1..G`` (0 for a row that
        ``levels=`` did not match; such a grouping works with ``g @ values``
        only).
    G : int
        The number of groups.
    levels : pandas.DataFrame
        ``G`` rows, one column per key variable: the values of the key in
        each group, in code order (row ``l`` is group ``l+1``).
    n : int
        The number of rows of the design.
    design : Design
        The design.
    """

    __array_priority__ = 100
    __array_ufunc__ = None

    def __init__(self, codes: np.ndarray, G: int, levels: pd.DataFrame, design: Any):
        self.codes = codes
        self.G = int(G)
        self.levels = levels
        self.n = int(codes.shape[0])
        self.design = design

    def __repr__(self) -> str:
        shown = self.levels.head(6)
        body = "\n".join("  " + ln for ln in shown.to_string().splitlines())
        more = f"\n  ... ({self.G - 6} more)" if self.G > 6 else ""
        return (f"<Groups: {self.G} group{'' if self.G == 1 else 's'} of {', '.join(map(str, self.levels.columns))}; "
                f"{self.n} rows>\n{body}{more}")

    def __len__(self) -> int:
        return self.n

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.G)

    @property
    def T(self) -> "GroupsT":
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

    def _index(self) -> pd.Index:
        lv = self.levels
        if lv.shape[1] == 1:
            return pd.Index(lv.iloc[:, 0], name=lv.columns[0])
        return pd.MultiIndex.from_frame(lv)

    # --- g @ values ---------------------------------------------------

    def __matmul__(self, values: Any) -> np.ndarray:
        """The value of each row's group: ``values[codes - 1]``, for a
        vector or a ``G x k`` matrix of values (NaN for a row without a
        group)."""
        if isinstance(values, (Groups, GroupsT)) or not hasattr(values, "__len__"):
            raise TypeError("`g @ values`: values must be an array with one value (row) per group.")
        v = np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values, dtype=np.float64)
        if v.ndim not in (1, 2) or v.shape[0] != self.G:
            raise ValueError(f"`values` must have one value (row) per group: {self.G}.")
        return _core.group_lookup(np.asfortranarray(v), np.ascontiguousarray(self.codes))


class GroupsT:
    """The transpose of a :class:`Groups`: ``g.T @ D``, ``g.T @ Y``, ``g1.T @ g2``."""

    __array_priority__ = 100
    __array_ufunc__ = None

    def __init__(self, g: Groups):
        self.groups = g

    @property
    def T(self) -> Groups:
        return self.groups

    @property
    def shape(self) -> tuple[int, int]:
        return (self.groups.G, self.groups.n)

    def __matmul__(self, other: Any) -> Any:
        from ._design import Design, _group_sums
        from ._options import n_threads

        g = self.groups
        if isinstance(other, Groups):
            codes, codes2 = g._sum_codes(), other._sum_codes()
            if other.n != g.n:
                raise ValueError(f"The groupings have different numbers of rows: {g.n} and {other.n}.")
            import scipy.sparse

            (p, j, x), = _core.crosstabs(np.ascontiguousarray(codes), g.G, [np.ascontiguousarray(codes2)],
                                         [other.G], None, n_threads())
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
        y = np.asarray(other.to_numpy() if hasattr(other, "to_numpy") else other, dtype=np.float64)
        if y.ndim not in (1, 2) or y.shape[0] != g.n:
            raise ValueError(f"`g.T @ Y`: Y must have one row per row of the design ({g.n}).")
        return _core.group_sum(np.ascontiguousarray(codes), g.G, np.asfortranarray(y), n_threads())


def design_groups(x: Any, key: Any, levels: pd.DataFrame | None = None) -> Groups:
    """The groups of the rows of a design, from the values of a key.

    Parameters
    ----------
    x
        A :class:`Design` (a row scale, ``s * D``, is ignored), or a
        :class:`RemoteDesign`: then ``key`` is the name of one column of its
        table and the result a :class:`RemoteGroups`, whose levels are read
        once from the database (see :class:`RemoteGroups`).
    key
        One or more variables whose combinations of values are the groups,
        given by their values, one per row of ``x``: an array or a pandas
        (or polars) Series, a DataFrame, a dict of such columns, or a list
        of them. A design in Python keeps only its terms, not the variables
        of its formula, so variables cannot be named: pass the values (for
        instance ``df["firm"]``).
    levels
        None, or the ``levels`` of a grouping made before (a DataFrame with
        one column per key variable): the rows are then coded against those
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
    >>> d = pd.DataFrame({"y": [1.0, 2, 3, 4], "firm": ["b", "a", "b", "a"]})
    >>> D = XtX.design_matrix("y ~ 1", d)
    >>> g = XtX.design_groups(D, d["firm"])
    >>> g.codes
    array([2, 1, 2, 1], dtype=int32)
    >>> g.T @ np.array([1.0, 2, 3, 4])
    array([6., 4.])

    On a remote design, the key is a column of the table; the grouping is
    reused by later operations without reading the levels again:

    >>> import duckdb
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> R = XtX.design_matrix("y ~ 1", con, table="d")
    >>> gr = XtX.design_groups(R, "firm")
    >>> gr.levels["firm"].tolist()
    ['a', 'b']
    >>> gr.T @ "y"
    array([6., 4.])
    >>> XtX.design_statistic(R, "mean", by=gr)
          Intercept
    firm           
    a           1.0
    b           1.0
    """
    from ._design import Design
    from ._remote import RemoteDesign

    if isinstance(x, RemoteDesign):
        from ._remote_groups import remote_groups

        return remote_groups(x, key, levels)
    if not isinstance(x, Design):
        raise TypeError("`x` must be a design made by design_matrix().")
    n = x.n
    names, cols = _key_parts(key, n)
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
    return Groups(np.ascontiguousarray(codes, dtype=np.int32), G, pd.DataFrame(data), x)


def _match_keys(cols: list[Any]) -> tuple[Any, np.ndarray]:
    """An Index (a MultiIndex for several variables) of the key rows, with
    a mask of the rows whose values are all present."""
    arrs, ok = [], np.ones(len(cols[0]), dtype=bool)
    for c in cols:
        if isinstance(c, pd.Categorical):
            a = np.asarray(c.astype(object))
        else:
            a = np.asarray(c)
        if a.dtype.kind == "b":
            a = a.astype(np.int64)
        s = pd.Series(a)
        ok &= ~s.isna().to_numpy()
        arrs.append(a)
    if len(arrs) == 1:
        return pd.Index(arrs[0]), ok
    return pd.MultiIndex.from_arrays(arrs), ok


def _matched(D: Any, names: list[str], cols: list[Any], levels: pd.DataFrame) -> Groups:
    """The rows of D coded against given levels (code 0 when not among them)."""
    if not isinstance(levels, pd.DataFrame) or levels.shape[1] != len(cols):
        raise ValueError("`levels` must be the `levels` of a grouping: a DataFrame with one column "
                         f"per key variable ({len(cols)}).")
    lcols = [_values(levels.iloc[:, j]) for j in range(levels.shape[1])]
    lidx, lok = _match_keys(lcols)
    if not lok.all() or lidx.has_duplicates:
        raise ValueError("`levels` must have no missing values and no repeated rows.")
    ridx, rok = _match_keys(cols)
    codes = np.zeros(D.n, dtype=np.int32)
    if rok.any():
        sub = ridx[rok]
        pos = lidx.get_indexer(sub)
        codes[rok] = (pos + 1).astype(np.int32)  # -1 (not found) gives 0
    return Groups(codes, len(levels), levels.reset_index(drop=True), D)
