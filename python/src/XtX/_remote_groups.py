"""Reusable groupings of the rows of a remote design, by one column of its table (kata vkse).

The levels are read once, when first needed (one ``GROUP BY`` of the key over the rows of the design);
the operations then send their own statements, grouped by the key in the database, and place the results on
those levels.  No row-level key comes to Python, and nothing depends on the order of the rows in the database.
"""

from __future__ import annotations

from ._graph import record, executing, _active, requested_counts
from functools import cached_property

import datetime
from decimal import Decimal
from typing import Any

import numpy as np

from ._numpy import unwrap
from ._groups import GroupStatistics, _table
from ._optional import pd


class RemoteGroups:
    """The groups of the rows of a remote design, made by :func:`design_groups` with a column name.

    The counterpart of :class:`Groups` for a :class:`RemoteDesign`: the groups are the values of one column
    of the design's table, among the rows of the design, sorted (numbers in increasing order, strings by code
    point, as :func:`design_groups` and ``design_statistic(D, by="column")`` order them).  The levels are read
    once, when first needed; every operation then groups in the database and returns its results in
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
      Use ``g1.T @ (w * g2)`` to sum the remote weight column w in each pair.
      See :func:`design_fuse` for products that stay in DuckDB.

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
        The number of rows of the design in each group, when levels were read.
    n : int
        The number of rows of the design.
    """

    __array_priority__ = 100
    __array_ufunc__ = None

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise NotImplementedError("np.asarray() of a remote grouping needs the rows in memory, and a remote design "
                                  "keeps them in the database; build the design from a data frame instead.")

    def __init__(self, design: Any, key: str, lazy: bool | None = None):
        self.lazy = bool(lazy)
        self.design = design
        self.key = key
        self._summaries = {}
        if lazy is False:
            self._metadata

    @property
    def n(self):
        return self.design.n

    @cached_property
    def _metadata(self):
        return _read_levels(self.design, self.key)

    @property
    def _index(self):
        return self._metadata[0]

    @cached_property
    def levels(self):
        return {self.key: np.asarray(self._index)}

    @property
    def G(self):
        if hasattr(self, "_size"):
            return self._size
        graph = _active.get()
        if graph is not None and "_metadata" not in self.__dict__:
            return graph.add("group_count", RemoteGroups._group_count, (self,), {}, scan=True)
        return len(self._index)

    def _group_count(self):
        from ._remote_dialects import DialectConnection

        if hasattr(self, "_size") or "_metadata" in self.__dict__ or isinstance(self.design._con, DialectConnection):
            return self.G
        grouped = _grouped(self, ["1"], True, "sum", None)
        row = self.design._query(f"SELECT COUNT(*) AS ng FROM ({grouped.sql}) AS grouped_rows")
        self._size = int(row["ng"].iloc[0])
        return self._size

    @property
    def counts(self):
        graph = _active.get()
        if graph is not None:
            return graph.add("counts", _Counts, (self,), {})
        if self.lazy and "_metadata" not in self.__dict__:
            return _Counts(self)
        return self._metadata[1]

    def __repr__(self) -> str:
        return (f"<RemoteGroups: {self.G} group{'' if self.G == 1 else 's'} of {self.key}; {self.n} rows>\n"
                f"{_table(self.levels, self.G)}")

    def __len__(self) -> int:
        return len(self.design)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.G)

    @property
    def T(self) -> "RemoteGroupsT":
        return RemoteGroupsT(self)

    def __rmul__(self, weights):
        """Weight each row of this indicator for a sparse crosstab."""
        from ._remote_columns import RemoteColumn
        from ._sparse import WeightedGroups

        if not isinstance(weights, RemoteColumn):
            raise TypeError("A remote grouping requires a remote weight column.")
        self.design._expr(weights, "weights")
        return WeightedGroups(self, weights)

    @record
    def __matmul__(self, values: Any):
        """The value of each row's group (``values`` has one value, or row, per group, in the order of ``levels``):
        a lazy column of the design, from a join on the key.  ``Z - g @ ((g.T @ Z) / g.counts[:, None])`` takes
        the group means out of the columns ``Z``."""
        if isinstance(values, GroupStatistics):
            values = values.values
        if isinstance(values, _Grouped) and values.g is self:
            if not values.nested or getattr(self.design._con, "dialect", None) != "sqlserver":
                return values.lookup()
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

    def _statistic(self, D: Any, stat: str, weights: Any) -> np.ndarray | _Grouped:
        """Sums or means (G x p) of the columns of D, through the statements of design_statistic(by=key)."""
        self._check_design(D)
        if (self.lazy or executing.get() is not None) and D.p:
            from ._remote_columns import design_columns

            z = design_columns(D)
            lazy = _grouped(self, [z[:, j] for j in range(z.k)], False, stat, weights)
            if lazy is not None:
                return lazy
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

    @record
    def __matmul__(self, other: Any) -> Any:
        from ._groups import Groups
        from ._remote import RemoteDesign
        from ._remote_scaled import RemoteScaled
        from ._remote_columns import RemoteColumn
        from ._sparse import WeightedGroups

        g, other = self.groups, unwrap(other)
        D = g.design
        if isinstance(other, WeightedGroups):
            if not isinstance(other.group, RemoteGroups):
                raise TypeError("Use two groupings of the same remote design.")
            return _crosstab(g, other.group, other.weights)
        if isinstance(other, RemoteScaled) and executing.get() is not None:
            g._check_design(other._base)
            return g._statistic(other._base, "sum", other._s)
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
        if g.lazy or executing.get() is not None:
            lazy = _grouped(g, ys, vec, "sum", None)
            if lazy is not None:
                return lazy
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
    if isinstance(v, Decimal) and v.is_finite():
        return format(v, "f")
    if isinstance(v, (float, np.floating)):
        return _sql_double(float(v))
    text = "'%s'" % str(v).replace("'", "''")
    if isinstance(v, datetime.datetime):
        return f"CAST({text} AS TIMESTAMP)"
    return f"CAST({text} AS DATE)" if isinstance(v, datetime.date) else text


def _lookup(g: RemoteGroups, v: np.ndarray, vec: bool) -> Any:
    """Join the values by level: a temporary table in DuckDB, a list of values in another database."""
    from . import _core
    from ._remote import _sql_double
    from ._remote_columns import RemoteColumn, _Node, _stem
    from ._remote_dialects import DialectConnection
    from ._remote_source import RelationConnection

    D = g.design
    key, conv = g._sql_key()
    levels = [format(x, "f") if isinstance(x, Decimal) else str(x) for x in g._index] if conv else list(g._index)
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
                D._con.execute(_core.sql_copy(stem, stem + "_r"))
            finally:
                D._con.unregister(stem + "_r")
        table = f"{stem} AS l"
    out = [f"{stem}_{j + 1}" for j in range(len(names))]
    node = _Node(stem, ", ".join(f"l.{a} AS {b}" for a, b in zip(names, out)), f" LEFT JOIN {table} ON {key} = l.k",
                 columns=tuple(out))
    return RemoteColumn(D, ["s.%s" % c for c in out], (node,), vec=vec)


def _crosstab(g1: RemoteGroups, g2: RemoteGroups, weights=None):
    import scipy.sparse

    D = g1.design
    if g2.design is not D:
        raise ValueError("The groupings were made on different remote designs.")
    (k1, c1), (k2, c2) = g1._sql_key(), g2._sql_key()
    value, source = "COUNT(*)", D._source
    if weights is not None:
        w = D._expr(weights, "weights")
        source = weights._relation(w)
        value = f"CASE WHEN COUNT({w}) = COUNT(*) THEN SUM(CAST(({w}) AS DOUBLE)) END"
    df = D._query(f"SELECT {k1} AS __xtx_a, {k2} AS __xtx_b, {value} AS __xtx_n "
                  f"FROM ({source}) AS s WHERE {D._filter} GROUP BY 1, 2")
    i = g1._positions(df["__xtx_a"].to_numpy(), c1)
    j = g2._positions(df["__xtx_b"].to_numpy(), c2)
    x = df["__xtx_n"].to_numpy(dtype=np.float64, na_value=np.nan)
    return scipy.sparse.csr_matrix((x, (i, j)), shape=(g1.G, g2.G))


def remote_groups(D: Any, key: Any, levels: Any = None, *, lazy: bool | None = None) -> RemoteGroups:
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
    return RemoteGroups(D, key, lazy)


def _read_levels(D, key):
    k, conv = D._group_key(key)  # (an exact key, such as a HUGEINT, is grouped by its text)
    df = D._query(f"SELECT {k} AS __xtx_g, COUNT(*) AS __xtx_n FROM ({D._source}) AS s WHERE {D._filter} "
                  "GROUP BY 1")
    D._remember_n(df["__xtx_n"].sum())
    return _metadata_from_rows(df, key, conv)


def _metadata_from_rows(df, key, conv):
    if conv is not None:
        df["__xtx_g"] = pd.Series([conv(v) for v in df["__xtx_g"]], index=df.index, dtype=object)
    if df["__xtx_g"].isna().any():
        raise ValueError(f"`key` has missing values (column `{key}`): every row of the design needs a group. Select "
                         f"the rows with a key first (for instance a view with `WHERE {key} IS NOT NULL`, as `table`).")
    # the order of design_statistic(D, by=key): sorted() of the values the database returns
    lv = pd.Index(df["__xtx_g"].unique()).sort_values()
    if len(lv) != len(df):
        raise ValueError(f"Distinct database keys for `{key}` became indistinguishable in Python.")
    counts = np.zeros(len(lv), dtype=np.int64)
    counts[lv.get_indexer(df["__xtx_g"])] = df["__xtx_n"].to_numpy(dtype=np.int64)
    return lv.rename(key), counts


def _checked_key(key):
    """Validate keys on the retained DuckDB rows in the same statement."""
    return (f"CASE WHEN ({key}) IS NULL OR (typeof({key}) IN ('FLOAT','DOUBLE') "
            f"AND isnan(TRY_CAST(({key}) AS DOUBLE))) THEN error('group key has missing values') "
            f"ELSE ({key}) END")


def _grouped(g, ys, vec, stat, weights):
    """Group over the filtered source, retaining the key in its database type."""
    from ._remote_dialects import DialectConnection

    D = g.design
    if weights is not None and stat == "mean" and isinstance(D._con, DialectConnection):
        return None  # division by zero differs across engines
    with D._using(*ys, weights):
        from ._remote_columns import _nodes_used
        exprs = [D._expr(y, "y") for y in ys]
        den = "COUNT(*)"
        if weights is not None:
            w = D._expr(weights, "weights")
            exprs = [f"CAST(({e}) AS DOUBLE) * CAST(({w}) AS DOUBLE)" for e in exprs]
            den = f"SUM(CAST(({w}) AS DOUBLE))"
        nodes = _nodes_used(D._extra, " ".join(exprs))
    key, _ = g._sql_key()
    if isinstance(D._con, DialectConnection):
        # Portable fallback where SQL cannot raise an error for a missing key.
        g._metadata
    else:
        key = _checked_key(key)
    items = [f"{key} AS __xtx_g"]
    for j, e in enumerate(exprs):
        value = f"SUM(CAST(({e}) AS DOUBLE))"
        if stat == "mean":
            value += f" / {den}"
        items.append(f"CASE WHEN COUNT(({e})) = COUNT(*) THEN {value} END AS v{j}")
    items.append("COUNT(*) AS __xtx_n")
    def query(source):
        return f"SELECT {', '.join(items)} FROM {source} AS s WHERE {D._filter} GROUP BY {key}"

    return _Grouped(g, query, len(exprs), vec, stat, nodes, (key, exprs))


class _Counts(np.lib.mixins.NDArrayOperatorsMixin):
    """Delay g.counts and g.counts[:, None] until a consumer needs the array."""

    def __init__(self, group, column=False):
        self.group, self.column = group, column

    def __array__(self, dtype=None, copy=None):
        values = self.group._metadata[1]
        out = np.asarray(values[:, None] if self.column else values, dtype=dtype)
        return out.copy() if copy else out

    def __len__(self):
        return self.group.G

    def __getitem__(self, index):
        if (not self.column and isinstance(index, tuple) and len(index) == 2 and
                isinstance(index[0], slice) and index[0] == slice(None) and index[1] is None):
            return _Counts(self.group, True)
        return np.asarray(self)[index]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if any(isinstance(x, _Counts) for x in kwargs.get("out", ())):
            raise TypeError("Group counts are read-only.")
        return getattr(ufunc, method)(*(np.asarray(a) if isinstance(a, _Counts) else a for a in args), **kwargs)


class _Grouped(np.lib.mixins.NDArrayOperatorsMixin):
    """One vector or matrix of aggregates, in the grouping's level order."""

    def __init__(self, g, query, k, vec, stat, nodes, inputs):
        self.inputs = inputs
        self.nodes = nodes
        self.nested = any(nd.id.startswith("__xtx_grp") for nd in nodes)
        self.g, self.query, self.k, self.vec, self.stat = g, query, k, vec, stat
        self.ndim = 1 if vec else 2

    @property
    def shape(self):
        return (self.g.G,) if self.vec else (self.g.G, self.k)

    @property
    def sql(self):
        from ._remote_columns import _render_nodes
        from ._remote_dialects import DialectConnection

        D = self.g.design
        required = None if isinstance(D._con, DialectConnection) else self.query("")
        return self.query(f"({_render_nodes(D._source, self.nodes, required)})")

    def __len__(self):
        return self.g.G

    def __array__(self, dtype=None, copy=None):
        df = self.g.design._query(self.sql)
        self.g.design._remember_n(df["__xtx_n"].sum())
        conv = self.g._sql_key()[1]
        if "_metadata" not in self.g.__dict__:
            self.g._metadata = _metadata_from_rows(df, self.g.key, conv)
            self.g.design._remember_n(self.g._metadata[1].sum())
            conv = None  # exact keys were converted in the returned frame
        pos = self.g._positions(df["__xtx_g"].to_numpy(), conv)
        out = np.full((len(self), self.k), np.nan if self.stat == "mean" else 0.0)
        out[pos] = df.iloc[:, 1:self.k + 1].to_numpy(dtype=float, na_value=np.nan)
        return np.asarray(out[:, 0] if self.vec else out, dtype=dtype)

    def to_numpy(self):
        return np.asarray(self)

    def __repr__(self):
        return repr(np.asarray(self))

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if any(isinstance(x, _Grouped) for x in kwargs.get("out", ())):
            raise TypeError("A lazy group statistic cannot be used as an output array.")
        return getattr(ufunc, method)(*(np.asarray(x) if isinstance(x, _Grouped) else x for x in args), **kwargs)

    def __truediv__(self, other):
        # Recognise the usual demeaning expression, including its shape.
        if isinstance(other, _Counts):
            match = other.group is self.g and other.column != self.vec
        elif "_metadata" in self.g.__dict__:
            match = np.array_equal(other, self.g.counts if self.vec else self.g.counts[:, None])
        else:
            match = False
        if self.stat == "sum" and match:
            items = ", ".join(f"v{j} / __xtx_n AS v{j}" for j in range(self.k))
            def query(source):
                return f"SELECT __xtx_g, {items}, __xtx_n FROM ({self.query(source)}) AS s"

            return _Grouped(self.g, query, self.k, self.vec, "mean", self.nodes, self.inputs)
        return np.asarray(self) / other

    def lookup(self):
        from ._remote_columns import RemoteColumn, _Node, _stem

        D = self.g.design
        stem = _stem("grp", D._types)
        names = [f"{stem}_{j}" for j in range(self.k)]
        items = ", ".join(f"l.v{j} AS {name}" for j, name in enumerate(names))
        cte = f"{stem}_rows" if self.nested else None
        nodes = self.nodes if self.nested else ()
        count = None
        if self.g in requested_counts.get() and "_metadata" not in self.g.__dict__:
            items += f", l.ng AS {stem}_ng"
            count = self.g

        def lookup_join(sql):
            if count is not None:
                sql = f"SELECT *, COUNT(*) OVER () AS ng FROM ({sql}) AS grouped_rows"
            return f" LEFT JOIN ({sql}) AS l ON {self.g._sql_key()[0]} = l.__xtx_g"

        join = lookup_join(self.query(cte) if cte else self.sql)
        shared = None
        # Repeating a factor lookup costs a second join. Restrict the
        # extra CTE to one prediction column, leaving wide inputs inline.
        if len(self.nodes) == 1:
            p = self.nodes[0]
            if p.id.startswith("__xtx_p") and p.join and len(p.columns) == 1:
                name = f"{stem}_rows"
                shared = (p.id, name, lookup_join(self.query(name)))
        nd = _Node(stem, items, join, tuple(n.id for n in nodes), cte, count, tuple(names), shared)
        return RemoteColumn(D, [f"s.{name}" for name in names], nodes + (nd,), vec=self.vec)

    @property
    def T(self):
        return _GroupedTranspose(self)


def _same_mean(x, g, means):
    """Match an unweighted mean, including the sums divided by group counts."""
    from ._graph import _Node
    from ._remote import RemoteDesign
    from ._remote_columns import RemoteColumn
    if not isinstance(means, _Node) or not isinstance(x, (RemoteDesign, RemoteColumn)):
        return False
    if means.name == "design_statistic":
        args = means.args
        return (len(args) in (2, 3) and unwrap(args[0]) is x and args[1] == "mean"
                and (args[2] if len(args) == 3 else means.kw.get("by")) is g
                and not means.kw.keys() - {"by"})
    if means.name == "divide" and not means.kw:
        sums = means.args[0]
        return (isinstance(sums, _Node) and sums.name == "matmul"
                and isinstance(sums.args[0], RemoteGroupsT) and sums.args[0].groups is g
                and unwrap(sums.args[1]) is x)
    return False


def _remote_within(x, g, means):
    from ._groups import GroupStatistics
    if isinstance(means, GroupStatistics):
        means = means.values
    from . import _core
    from ._remote_columns import _render_nodes
    if isinstance(means, _Grouped) and means.stat == "mean" and not means.vec and not means.nested:
        D = g.design
        key, exprs = means.inputs
        cols = ", ".join(f"CAST(({e}) AS DOUBLE) AS x{i}" for i, e in enumerate(exprs, 1))
        src = _render_nodes(D._source, means.nodes)
        rows = f"SELECT {key} AS g, {cols} FROM ({src}) AS s WHERE {D._filter}"
        sql = _core.sql_within(getattr(D._con, "dialect", "duckdb"), g.G, means.k, rows, D._n or 0)
        if sql:
            row = D._query(sql)
            if row.pop("valid").fillna(False).iloc[0]:
                D._remember_n(row.pop("nrows").iloc[0])
                out = np.empty((means.k, means.k))
                j, i = np.tril_indices(means.k)
                out[i, j] = out[j, i] = row.to_numpy(dtype=float)[0]
                return out
    z = x - g @ means
    return z.T @ z


class _GroupedTranspose:
    def __init__(self, x):
        self.x = x

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.x, dtype=dtype).T

    @record
    def __matmul__(self, other):
        x = self.x
        if other is not x:
            return np.asarray(self) @ other
        i, j = np.triu_indices(x.k)
        items = []
        for a, b in zip(i, j):
            product = f"v{a} * v{b}"
            items.append(f"CASE WHEN COUNT({product}) = COUNT(*) THEN COALESCE(SUM({product}), 0) END AS p{len(items)}")
        out = np.zeros((x.k, x.k))
        if x.k:
            row = x.g.design._query(f"SELECT {', '.join(items)}, COUNT(*) AS ng FROM ({x.sql}) AS s")
            x.g._size = int(row.pop("ng").iloc[0])
            out[i, j] = out[j, i] = row.to_numpy(dtype=float, na_value=np.nan)[0]
        return out[0, 0] if x.vec else out


def _remote_group_diagnostic(g, stat, h):
    """Keep scalar summaries with the grouping. Never retain the edges."""
    from ._groups import _components, _group_sizes
    from ._remote_dialects import DialectConnection

    d = g.design
    if h is not None:
        h._check_design(d)
    key = (g.key, h.key if h is not None else None)
    if stat in g._summaries.get(key, {}):
        return g._summaries[key][stat]
    if h is None and "_metadata" in g.__dict__:
        g._summaries[key] = _group_sizes(g._metadata[1])
        return g._summaries[key][stat]
    keys = [g._sql_key()[0]]
    if h is not None:
        keys.append(h._sql_key()[0])
    names = [f"k{i}" for i in range(len(keys))]
    items = ", ".join(f"{key} AS {name}" for key, name in zip(keys, names))
    grouped = ", ".join(dict.fromkeys(keys))
    cells = (f"SELECT {items}, COUNT(*) AS ncell FROM ({d._source}) AS s "
             f"WHERE {d._filter} GROUP BY {grouped}")
    missing = [f"{k} IS NULL" for k in names]
    if not isinstance(d._con, DialectConnection):
        missing.extend(f"typeof({k}) IN ('FLOAT','DOUBLE') AND isnan(TRY_CAST({k} AS DOUBLE))" for k in names)
    invalid = f"CASE WHEN {' OR '.join(missing)} THEN 1 ELSE 0 END"
    if stat == "components":
        # Dense ranks preserve exact key equality without sending raw keys.
        df = d._query("SELECT DENSE_RANK() OVER (ORDER BY k0) AS a, DENSE_RANK() OVER (ORDER BY k1) AS b, "
                      f"ncell, {invalid} AS bad FROM ({cells}) AS cells")
        if df["bad"].any():
            raise ValueError("The group key has missing values.")
        a = df["a"].to_numpy(dtype=np.int64)
        b = df["b"].to_numpy(dtype=np.int64)
        ng, nh = int(a.max(initial=0)), int(b.max(initial=0))
        result = _group_sizes(df["ncell"].to_numpy())
        result["components"] = _components(a - 1, b - 1, ng, nh)
    else:
        summary = ["COUNT(*) AS nc", "MIN(ncell) AS lo", "MAX(ncell) AS hi",
                   "COUNT(CASE WHEN ncell = 1 THEN 1 END) AS ns", f"MAX({invalid}) AS bad"]
        if h is not None:
            summary += ["COUNT(DISTINCT k0) AS ng", "COUNT(DISTINCT k1) AS nh"]
        row = d._query(f"SELECT {', '.join(summary)} FROM ({cells}) AS cells")
        nc = int(row["nc"].iloc[0])
        if nc and row["bad"].iloc[0]:
            raise ValueError("The group key has missing values.")
        ng = int(row["ng"].iloc[0]) if h is not None else nc
        nh = int(row["nh"].iloc[0]) if h is not None else 0
        lo, hi = (int(row[k].iloc[0]) for k in ("lo", "hi")) if nc else (0, 0)
        result = dict(occupied=nc, singletons=int(row["ns"].iloc[0]), min_size=lo, max_size=hi, balanced=lo == hi)
    g._size = ng
    if h is not None:
        h._size = nh
        nc = result["occupied"]
        full = nc == ng * nh
        result["balanced"] = full and result["balanced"]
        if nc in (ng, nh):
            result["components"] = min(ng, nh)
        elif full:
            result["components"] = 1
        h._summaries[h.key, g.key] = dict(result, nested=nc == nh)
        result["nested"] = nc == ng
    g._summaries[key] = result
    return result[stat]
