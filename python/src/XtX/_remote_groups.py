"""Reusable groupings of the rows of a remote design, by one column of its table (kata vkse).

The levels are read once, when the grouping is made (one ``GROUP BY`` of the key over the rows of the design);
the operations then send their own statements, grouped by the key in the database, and place the results on
those levels.  No row-level key comes to Python, and nothing depends on the order of the rows in the database.
"""

from __future__ import annotations

import datetime
from typing import Any

import numpy as np

from ._numpy import unwrap
from ._groups import _table
from ._optional import pd


class RemoteGroups:
    """The groups of the rows of a remote design, made by :func:`design_groups` with a column name.

    The counterpart of :class:`Groups` for a :class:`RemoteDesign`: the groups are the values of one column
    of the design's table, among the rows of the design, sorted (numbers in increasing order, strings by code
    point, as :func:`design_groups` and ``design_statistic(D, by="column")`` order them).  The levels are read
    once, when the grouping is made; every operation then groups in the database and returns its results in
    the order of ``levels``:

    * ``design_statistic(D, "sum" | "mean", by=g, weights=...)``: sums or means of the columns of the design
      within each group, an array in the order of the levels (the statements of ``by="column"``);
    * ``g.T @ D``: the sums of the columns of ``D`` within each group, a ``G x p`` array;
    * ``g.T @ y``: the sums of ``y`` within each group, with ``y`` a column or SQL expression of the table,
      a column of the design (a :class:`RemoteColumn`), or a list of them (``G`` or ``G x K``); a missing
      ``y`` makes the sum of its group NaN;
    * ``g @ values``: the value of its group in each row (``values`` has one value, or row, per group), a lazy
      column of the design;
    * ``g1.T @ g2``: the number of rows in each pair of groups, a SciPy sparse ``G1 x G2`` matrix (CSR).

    A grouping belongs to its design: using it with another design (even one made again from the same
    table) raises an error.  A key value that is not among the levels (the table changed since the grouping
    was made) is an error; a level that no longer has rows gets a sum of 0 (a mean of NaN).

    Attributes
    ----------
    design : RemoteDesign
        The design.
    key : str
        The column.
    G : int
        The number of groups.
    levels : dict of numpy.ndarray
        ``G`` rows and one column, named by the key: the value of the key in each group.
    counts : numpy.ndarray
        The number of rows of the design in each group, when the grouping was made.
    n : int
        The number of rows of the design.
    """

    __array_priority__ = 100
    __array_ufunc__ = None

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise NotImplementedError("np.asarray() of a remote grouping needs the rows in memory, and a remote design "
                                  "keeps them in the database; build the design from a data frame instead.")

    def __init__(self, design: Any, key: str, levels: pd.Index, counts: np.ndarray):
        self.design = design
        self.key = key
        self._index = levels.rename(key)
        self.levels = {key: np.asarray(levels)}
        self.counts = counts
        self.G = len(levels)
        self.n = design.n

    def __repr__(self) -> str:
        return (f"<RemoteGroups: {self.G} group{'' if self.G == 1 else 's'} of {self.key}; {self.n} rows>\n"
                f"{_table(self.levels, self.G)}")

    def __len__(self) -> int:
        return self.n

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.G)

    @property
    def T(self) -> "RemoteGroupsT":
        return RemoteGroupsT(self)

    def __matmul__(self, values: Any):
        """The value of each row's group (``values`` has one value, or row, per group, in the order of ``levels``):
        a lazy column of the design, from a join on the key.  ``Z - g @ ((g.T @ Z) / g.counts[:, None])`` takes
        the group means out of the columns ``Z``."""
        values = unwrap(values)
        if isinstance(values, (RemoteGroups, RemoteGroupsT)) or not hasattr(values, "__len__"):
            raise TypeError("`g @ values`: values must be an array with one value (row) per group.")
        v = np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else values, dtype=np.float64)
        if v.ndim not in (1, 2) or v.shape[0] != self.G or 0 in v.shape:
            raise ValueError(f"`values` must have one value (row) per group: {self.G}.")
        return _lookup(self, v.reshape(self.G, -1), v.ndim == 1)

    # --- internals ----------------------------------------------------

    def _check_design(self, D: Any) -> None:
        if D is not self.design:
            raise ValueError("The grouping was made on another remote design (a design made again from the same "
                             "data is another design: make the grouping again on this one).")

    def _sql_key(self) -> tuple[str, Any]:
        """The SQL of the key and the conversion of its values (exact keys, see RemoteDesign._group_key)."""
        return self.design._group_key(self.key)

    def _positions(self, values: Any, conv: Any = None) -> np.ndarray:
        """The level of each key value returned by the database (0-based); `conv` converts the text of an exact
        key."""
        if conv is not None:
            values = np.array([conv(v) for v in values], dtype=object)
        if pd.isna(values).any():
            raise ValueError(f"`{self.key}` has missing values among the rows of the design: the table has "
                             "changed since the grouping was made.")
        pos = self._index.get_indexer(pd.Index(values))
        if (pos < 0).any():
            raise ValueError(f"`{self.key}` has values that are not levels of the grouping: the table has changed "
                             "since the grouping was made; make the grouping again.")
        return pos

    def _statistic(self, D: Any, stat: str, weights: Any) -> np.ndarray:
        """Sums or means (G x p) of the columns of D, through the statements of design_statistic(by=key)."""
        self._check_design(D)
        ug, S = D._colsums(self.key, weights, stat == "mean")
        out = np.full((self.G, D.p), np.nan if stat == "mean" else 0.0)
        out[self._positions(np.asarray(ug))] = S
        return out


class RemoteGroupsT:
    """The transpose of a :class:`RemoteGroups`: ``g.T @ D``, ``g.T @ y``, ``g1.T @ g2``."""

    __array_priority__ = 100
    __array_ufunc__ = None

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise NotImplementedError("np.asarray() of a remote grouping needs the rows in memory, and a remote design "
                                  "keeps them in the database; build the design from a data frame instead.")

    def __init__(self, g: RemoteGroups):
        self.groups = g

    @property
    def T(self) -> RemoteGroups:
        return self.groups

    @property
    def shape(self) -> tuple[int, int]:
        return (self.groups.G, self.groups.n)

    def __matmul__(self, other: Any) -> Any:
        from ._groups import Groups
        from ._remote import RemoteDesign
        from ._remote_columns import RemoteColumn

        g, other = self.groups, unwrap(other)
        D = g.design
        if isinstance(other, RemoteDesign):
            return g._statistic(other, "sum", None)
        if isinstance(other, RemoteGroups):
            return _crosstab(g, other)
        if isinstance(other, (RemoteGroupsT, Groups)):
            raise TypeError("Use `g1.T @ g2` with two groupings of the same remote design.")
        if isinstance(other, RemoteColumn):
            vec = other._vec
            ys = [other[:, j] for j in range(other.k)]
        elif isinstance(other, str):
            vec, ys = True, [other]
        elif isinstance(other, (list, tuple)) and other:
            vec, ys = False, list(other)
        else:
            raise TypeError("`g.T @ y`: y must be a remote design, a grouping of it, a column or SQL expression of "
                            "the table (a string), a column of the design, or a list of them.")
        with D._using(*ys):
            exprs = [D._expr(y, "y") for y in ys]
            src = D._desc_for(" ".join(exprs))[0]
        items = ", ".join(f"SUM(CAST(({e}) AS DOUBLE)) AS __xtx_s{j}, COUNT(*) - COUNT(({e})) AS __xtx_n{j}"
                          for j, e in enumerate(exprs))
        k, conv = g._sql_key()
        df = D._query(f"SELECT {k} AS __xtx_g, {items} FROM ({src}) AS s WHERE {D._filter} GROUP BY 1")
        pos = g._positions(df["__xtx_g"].to_numpy(), conv)
        out = np.zeros((g.G, len(exprs)))
        for j in range(len(exprs)):
            s = pd.to_numeric(df[f"__xtx_s{j}"]).to_numpy(dtype=np.float64, copy=True)
            s[pd.to_numeric(df[f"__xtx_n{j}"]).to_numpy() > 0] = np.nan  # (a missing y: its group is missing)
            out[pos, j] = s
        return out[:, 0] if vec else out


def _literal(v: Any) -> str:
    """A level of a key as SQL."""
    from ._remote import _sql_double

    if isinstance(v, (bool, np.bool_)):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return _sql_double(float(v))
    text = "'%s'" % str(v).replace("'", "''")
    if isinstance(v, datetime.datetime):
        return f"CAST({text} AS TIMESTAMP)"
    return f"CAST({text} AS DATE)" if isinstance(v, datetime.date) else text


def _lookup(g: RemoteGroups, v: np.ndarray, vec: bool) -> Any:
    """The rows of `v` (G x k) of each row's group, as a column: a join to the values by level.  In DuckDB they are
    in a temporary table, which lives as long as the connection (R's xtx_c_lookup()); elsewhere in the statement, so
    that no right to create tables is needed."""
    from ._remote import _sql_double
    from ._remote_columns import RemoteColumn, _Node, _stem
    from ._remote_dialects import DialectConnection
    from ._remote_source import RelationConnection

    D = g.design
    key, conv = g._sql_key()
    levels = [str(x) for x in g._index] if conv is not None else list(g._index)
    names = ["v%d" % (j + 1) for j in range(v.shape[1])]
    stem = _stem("lk", D._types)
    if isinstance(D._con, DialectConnection):
        rows = ", ".join("(%s, %s)" % (_literal(lv), ", ".join(_sql_double(float(x)) for x in r))
                         for lv, r in zip(levels, v))
        table = "(VALUES %s) AS l(k, %s)" % (rows, ", ".join(names))
    else:
        frame = pd.DataFrame({"k": levels if conv is not None else g._index, **dict(zip(names, v.T))})
        if isinstance(D._con, RelationConnection):
            D._con.write(stem, frame)
        else:
            D._con.register(stem + "_r", frame)
            try:
                D._con.execute(f'CREATE TEMPORARY TABLE "{stem}" AS SELECT * FROM "{stem}_r"')
            finally:
                D._con.unregister(stem + "_r")
        table = f'"{stem}" AS l'
    out = [f"{stem}_{j + 1}" for j in range(len(names))]
    node = _Node(stem, ", ".join(f"l.{a} AS {b}" for a, b in zip(names, out)), f" LEFT JOIN {table} ON {key} = l.k")
    return RemoteColumn(D, ["s.%s" % c for c in out], (node,), vec=vec)


def _crosstab(g1: RemoteGroups, g2: RemoteGroups):
    import scipy.sparse

    D = g1.design
    if g2.design is not D:
        raise ValueError("The groupings were made on different remote designs.")
    (k1, c1), (k2, c2) = g1._sql_key(), g2._sql_key()
    df = D._query(f"SELECT {k1} AS __xtx_a, {k2} AS __xtx_b, COUNT(*) AS __xtx_n "
                  f"FROM ({D._source}) AS s WHERE {D._filter} GROUP BY 1, 2")
    i = g1._positions(df["__xtx_a"].to_numpy(), c1)
    j = g2._positions(df["__xtx_b"].to_numpy(), c2)
    x = df["__xtx_n"].to_numpy(dtype=np.float64)
    return scipy.sparse.csr_matrix((x, (i, j)), shape=(g1.G, g2.G))


def remote_groups(D: Any, key: Any, levels: Any = None) -> RemoteGroups:
    """See :func:`XtX.design_groups`: the grouping of a remote design by a column of its table."""
    if levels is not None:
        raise NotImplementedError("`levels=` is not available for a remote design: its grouping takes the levels of "
                                  "the key among the rows of the design.")
    if isinstance(key, (list, tuple, dict)) or hasattr(key, "columns"):
        raise NotImplementedError("A remote grouping has one key: the name of a column of the table (several key "
                                  "variables are not supported).")
    if not isinstance(key, str):
        raise TypeError("For a remote design `key` is the name of a column of its table (a string).")
    if key not in D._types:
        raise ValueError(f"`key`: `{key}` is not a column of the table of the design (a remote grouping takes a "
                         "column name, not a SQL expression).")
    k, conv = D._group_key(key)  # (an exact key, such as a HUGEINT, is grouped by its text)
    df = D._query(f"SELECT {k} AS __xtx_g, COUNT(*) AS __xtx_n FROM ({D._source}) AS s WHERE {D._filter} "
                  "GROUP BY 1")
    if conv is not None:
        df["__xtx_g"] = pd.Series([conv(v) for v in df["__xtx_g"]], index=df.index, dtype=object)
    if df["__xtx_g"].isna().any():
        raise ValueError(f"`key` has missing values (column `{key}`): every row of the design needs a group. Select "
                         f"the rows with a key first (for instance a view with `WHERE {key} IS NOT NULL`, as `table`).")
    # the order of design_statistic(D, by=key): sorted() of the values the database returns
    lv = pd.Index(sorted(df["__xtx_g"].unique()))
    counts = np.zeros(len(lv), dtype=np.int64)
    counts[lv.get_indexer(df["__xtx_g"])] = df["__xtx_n"].to_numpy(dtype=np.int64)
    return RemoteGroups(D, key, lv, counts)
