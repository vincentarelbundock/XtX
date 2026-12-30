"""Reusable groupings of the rows of a remote design, by one column of its table (kata vkse).

The levels are read once, when first needed (one ``GROUP BY`` of the key over the rows of the design);
the operations then send their own statements, grouped by the key in the database, and place the results on
those levels.  No row-level key comes to Python, and nothing depends on the order of the rows in the database.
"""

from __future__ import annotations

from ._graph import record, executing, active, requested_counts
from functools import cached_property

import contextlib
import datetime
from decimal import Decimal
from typing import Any

import numpy as np

from ._numpy import floats, unwrap
from ._groups import GroupStatistics, _na_msg, _table
from ._optional import pd
from . import _core


class RemoteGroups:
    """The groups of the rows of a remote design, made by :func:`design_groups` with a column name.

    The counterpart of :class:`Groups` for a :class:`RemoteDesign`: the groups are the values of one column
    of the design's table, among the rows of the design, sorted (numbers in increasing order, strings by code
    point, the values of an ENUM type as it declares them; ``design_statistic(D, by="column")`` sorts those by
    value).  The levels are read once, when first needed; every operation then groups in the database and
    returns its results in the order of ``levels``:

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
        levels = np.asarray(self._index)
        return {self.key: levels.astype(np.int32) if levels.dtype.kind == "b" else levels}  # (as in memory)

    @property
    def G(self):
        if hasattr(self, "_size"):
            return self._size
        graph = active()
        if graph is not None and "_metadata" not in self.__dict__:
            return graph.add("group_count", RemoteGroups._group_count, (self,), {}, scan=True)
        return len(self._index)

    def _group_count(self):
        if hasattr(self, "_size") or "_metadata" in self.__dict__ or not self.design._duckdb:
            return self.G
        grouped = _grouped(self, ["1"], True, "sum", None)
        self._size = int(self.design._query(_core.sql_text("count", grouped.sql))["n"].iloc[0])
        return self._size

    @property
    def counts(self):
        graph = active()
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
            return values.lookup()
        values = unwrap(values)
        if isinstance(values, (RemoteGroups, RemoteGroupsT)) or not hasattr(values, "__len__"):
            raise TypeError("`g @ values`: values must be an array with one value (row) per group.")
        v = floats(values, "`values`")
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

    def _positions(self, values: Any, conv: Any = None, counts: Any = None) -> np.ndarray:
        """The level of each key value returned by the database (0-based); `conv` converts the text of an exact
        key.  `counts`: the values are those of every group, and these its rows, so that levels not yet known are
        read from them and not by a query of their own."""
        if counts is not None and "_metadata" not in vars(self):
            df = pd.DataFrame({"k1": values, "n": np.asarray(counts)})
            self._metadata = _metadata_from_rows(df, self.key, conv)
            self.design._remember_n(self._metadata[1].sum())
        if conv is not None:
            values = np.array([conv(v) for v in values], dtype=object)
        if pd.isna(values).any():
            if "_metadata" not in vars(self):
                raise ValueError(_na_msg(self.key))
            raise ValueError(f"`{self.key}` has missing values among the rows of the design: the table has "
                             "changed since the grouping was made.")
        pos = self._index.get_indexer(pd.Index(values))
        if (pos < 0).any():
            raise ValueError(f"`{self.key}` has values that are not levels of the grouping: the table has changed "
                             "since the grouping was made; make the grouping again.")
        return pos

    def _statistic(self, D: Any, stat: str, weights: Any, scale: Any = None) -> np.ndarray | _Grouped:
        """Sums or means (G x p) of the columns of D, its rows multiplied by `scale`, through the statements of
        design_statistic(by=key)."""
        self._check_design(D)
        if (self.lazy or executing.get() is not None) and D.p:
            from ._remote_columns import design_columns

            z = design_columns(D) if scale is None else scale * design_columns(D)
            lazy = _grouped(self, [z[:, j] for j in range(z.k)], False, stat, weights)
            if lazy is not None:
                return lazy
        ug, S, rows = D._colsums(self.key, weights, stat == "mean", scale)
        self._positions(rows.index, counts=rows)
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
        from ._remote import RemoteDesign, _responses
        from ._remote_scaled import RemoteScaled
        from ._remote_columns import RemoteColumn
        from ._sparse import WeightedGroups

        g, other = self.groups, unwrap(other)
        D = g.design
        if isinstance(other, WeightedGroups):
            if not isinstance(other.group, RemoteGroups):
                raise TypeError("Use two groupings of the same remote design.")
            return _crosstab(g, other.group, other.weights)
        if isinstance(other, RemoteScaled):
            return g._statistic(other._base, "sum", other._s)
        if isinstance(other, RemoteDesign):
            return g._statistic(other, "sum", None)
        if isinstance(other, RemoteGroups):
            return _crosstab(g, other)
        if isinstance(other, (RemoteGroupsT, Groups)):
            raise TypeError("Use `g1.T @ g2` with two groupings of the same remote design.")
        if not isinstance(other, (RemoteColumn, str)) and not (isinstance(other, (list, tuple)) and other):
            raise TypeError("`g.T @ y`: y must be a remote design, a grouping of it, a column or SQL expression of "
                            "the table (a string), a column of the design, or a list of them.")
        ys, vec = _responses(other)
        if g.lazy or executing.get() is not None:
            lazy = _grouped(g, ys, vec, "sum", None)
            if lazy is not None:
                return lazy
        exprs = [D._expr(y, "y") for y in ys]
        src = D._desc_for(" ".join(exprs), D._nodes(*ys))[0]
        k, conv = g._sql_key()
        df = D._query(_reduce(D, "sum", f"({src})", [(k, conv)], exprs))
        pos = g._positions(df["k1"], conv, df["n"])
        out = np.zeros((g.G, len(exprs)))
        out[pos] = df.iloc[:, 1:-1].to_numpy(dtype=np.float64, na_value=np.nan)  # (a missing y: its group is missing)
        return out[:, 0] if vec else out


def _literal(v: Any, dialect: str = "duckdb") -> str:
    """A level of a key as SQL, times to the last digit."""
    if isinstance(v, (bool, np.bool_)):
        return str(v).upper()
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, Decimal) and v.is_finite():
        return format(v, "f")
    if isinstance(v, (float, np.floating)):
        return _core.sql_text("constants", None, float(v))
    kind = None
    if isinstance(v, datetime.datetime):
        kind = "TIMESTAMP"
    elif isinstance(v, datetime.date):
        kind = "DATE"
    elif isinstance(v, datetime.time):
        kind = "TIME"
    elif isinstance(v, datetime.timedelta) and dialect in ("mysql", "mariadb"):  # (their drivers read TIME so)
        us = v // datetime.timedelta(microseconds=1)
        sign, us = "-" if us < 0 else "", abs(us)
        v = f"{sign}{us // 3600000000:02d}:{us // 60000000 % 60:02d}:{us // 1000000 % 60:02d}.{us % 1000000:06d}"
        kind = "TIME"
    if dialect == "postgres" and getattr(v, "tzinfo", None) is not None:  # (it ignores the zone of the other literals)
        kind += " WITH TIME ZONE"
    return _core.sql_text("constants", str(v), None, kind)


def _lookup(g: RemoteGroups, v: np.ndarray, vec: bool) -> Any:
    """Join the values by level: a temporary table in DuckDB, a list of values in another database."""
    from ._remote import _sql_column
    from ._remote_columns import RemoteColumn, _Node, _stem
    from ._remote_dialects import DialectConnection
    from ._remote_source import RelationConnection, _drop_later, _drop_unused, in_turn

    D = g.design
    levels = g._index
    key, conv = g._sql_key()
    if conv is not None:
        levels = [format(x, "f") if isinstance(x, Decimal) else str(x) for x in levels]
    names = ["v%d" % (j + 1) for j in range(v.shape[1])]
    stem = _stem("lk", D._types)
    if isinstance(D._con, DialectConnection):
        join = _core.sql_text("join_values", [_literal(x, D._con.dialect) for x in levels], v.ravel(), key, conv is not None)
    else:
        frame = pd.DataFrame({"k1": levels, **dict(zip(names, v.T))})
        with in_turn(D._con):
            _drop_unused(D._con)
            if isinstance(D._con, RelationConnection):
                D._con.write(stem, frame)
            else:
                D._con.register(stem + "_r", frame)
                try:
                    D._con.execute(_core.sql_text("copy", stem, stem + "_r"))
                finally:
                    D._con.unregister(stem + "_r")
        join = _core.sql_text("join", stem, key, conv is not None)
    out = [f"{stem}_{j + 1}" for j in range(len(names))]
    node = _Node(stem, _core.sql_text("joined", out), join, columns=tuple(out))
    if not isinstance(D._con, DialectConnection):
        _drop_later(node, D._con, stem)
    return RemoteColumn(D, [_sql_column(c) for c in out], (node,), vec=vec)


def _crosstab(g1: RemoteGroups, g2: RemoteGroups, weights=None):
    import scipy.sparse

    D = g1.design
    if g2.design is not D:
        raise ValueError("The groupings were made on different remote designs.")
    keys = [g1._sql_key(), g2._sql_key()]
    w, source = [], D._source
    if weights is not None:
        w = [D._expr(weights, "weights")]
        source = weights._relation(w[0])
    df = D._query(_reduce(D, "sum", f"({source})", keys, w))
    for g, k, (_, conv) in zip((g1, g2), ("k1", "k2"), keys):
        rows = df.groupby(k, sort=False, dropna=False, observed=True)["n"].sum()
        g._positions(rows.index, conv, rows)
    i = g1._positions(df["k1"].to_numpy(), keys[0][1])
    j = g2._positions(df["k2"].to_numpy(), keys[1][1])
    x = df["v1" if w else "n"].to_numpy(dtype=np.float64, na_value=np.nan)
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
    k = D._group_key(key)
    df = D._query(_reduce(D, "sum", f"({D._source})", [k], []))
    D._remember_n(df["n"].sum())
    return _metadata_from_rows(df, key, k[1])


@contextlib.contextmanager
def _labels(name: str):
    """The error of keys that cannot be the labels of groups, where they are compared and sorted."""
    try:
        yield
    except TypeError:
        raise ValueError(f"The values of the grouping variable `{name}` cannot be the labels of groups: they are lists, "
                         "structures or bytes, or both numbers and text (SQLite). Group by a column of one simple type, "
                         "with NULL for a missing value.") from None


def _metadata_from_rows(df, key, conv, declared=True):
    """The levels in the rows of a statement and the rows of each.  `declared`: the values of an ENUM type in its order,
    as those of a categorical in a grouping in memory; else sorted, as the labels of a vector `by`."""
    if conv is not None:
        df["k1"] = pd.Series([conv(v) for v in df["k1"]], index=df.index, dtype=object)
    if df["k1"].isna().any():
        raise ValueError(_na_msg(key))
    with _labels(key):
        lv = pd.Index(df["k1"].unique())
        lv = pd.Index(np.asarray((lv if declared else pd.Index(np.asarray(lv))).sort_values()))
    if len(lv) != len(df):
        raise ValueError(f"Distinct database keys for `{key}` became indistinguishable in Python.")
    counts = np.zeros(len(lv), dtype=np.int64)
    counts[lv.get_indexer(df["k1"])] = df["n"].to_numpy(dtype=np.int64)
    return lv.rename(key), counts


def _reduce(D, stat, source, keys, exprs, w=None, strict=False, constant=False):
    """The statement of a statistic of columns within groups, as the core writes it (xtx_sql_reduce() in
    core/sqltext.c).  `keys`: pairs of _group_key().  `strict`: for a join or another statement to read, where the database itself refuses a missing
    key and an invalid weight."""
    return _core.sql_text("reduce", stat, source, D._filter, [k for k, _ in keys], exprs, w,
                          D._dialect, strict, constant, [c is not None for _, c in keys])


def _grouped(g, ys, vec, stat, weights):
    """Group over the filtered source, retaining the key in its database type."""
    D = g.design
    if weights is not None and stat == "mean" and not D._duckdb:
        return None  # division by zero differs across engines
    from ._remote_columns import _nodes_used
    nodes = D._nodes(*ys, weights)
    exprs = [D._expr(y, "y") for y in ys]
    w = None if weights is None else D._expr(weights, "weights")
    nodes = _nodes_used(nodes, " ".join([*exprs, w or ""]))
    if w is not None and stat == "sum":
        exprs, w = [_core.sql_text("fn", "*", [e, w]) for e in exprs], None
    if not D._duckdb:
        # Portable fallback where SQL cannot raise an error for a missing key.
        g._metadata
    return _Grouped(g, exprs, vec, stat, nodes, w)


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

    def __init__(self, g, exprs, vec, stat, nodes, w=None):
        self.exprs, self.w = exprs, w
        self.nodes = nodes
        self.nested = any(nd.id.startswith("__xtx_grp") for nd in nodes)
        self.g, self.vec, self.stat = g, vec, stat
        self.k = len(exprs) * (1 + (stat == "mean_sd"))
        self.ndim = 1 if vec else 2

    def query(self, source, strict=True):
        return _reduce(self.g.design, self.stat, source, [self.g._sql_key()], self.exprs, self.w, strict)

    @property
    def shape(self):
        return (self.g.G,) if self.vec else (self.g.G, self.k)

    @property
    def sql(self):
        return self._statement(strict=True)

    def _statement(self, strict):
        from ._remote_columns import _render_nodes

        D = self.g.design
        required = self.query("") if D._duckdb else None
        return self.query(f"({_render_nodes(D._source, self.nodes, required)})", strict)

    def __len__(self):
        return self.g.G

    def __array__(self, dtype=None, copy=None):
        df = self.g.design._query(self._statement(strict=False))
        self.g.design._remember_n(df["n"].sum())
        pos = self.g._positions(df["k1"], self.g._sql_key()[1], df["n"])
        out = np.full((len(self), self.k), np.nan if self.stat == "mean" else 0.0)
        out[pos] = df.iloc[:, 1:self.k + 1].to_numpy(dtype=float, na_value=np.nan)
        return np.asarray(out[:, 0] if self.vec else out, dtype=dtype)

    def to_numpy(self):
        return np.asarray(self)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)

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
            return _Grouped(self.g, self.exprs, self.vec, "mean", self.nodes)
        return np.asarray(self) / other

    def lookup(self):
        from ._remote_columns import RemoteColumn, _Node, _stem

        D = self.g.design
        stem = _stem("grp", D._types)
        names = [f"{stem}_{j}" for j in range(self.k)]
        cte = f"{stem}_rows" if self.nested else None
        nodes = self.nodes if self.nested else ()
        count = self.g if self.g in requested_counts.get() and "_metadata" not in self.g.__dict__ else None
        items = _core.sql_text("joined", names, None if count is None else f"{stem}_ng")
        key, conv = self.g._sql_key()

        def lookup_join(sql):
            return _core.sql_text("join", f"({sql})", key, conv is not None, count is not None)

        join = lookup_join(self.query(cte) if cte else self.sql)
        shared = None
        # Repeating a factor lookup costs a second join. Restrict the
        # extra CTE to one prediction column, leaving wide inputs inline.
        if len(self.nodes) == 1:
            p = self.nodes[0]
            if p.id.startswith("__xtx_p") and p.join and len(p.columns) == 1:
                name = f"{stem}_rows"
                shared = (p.id, name, lookup_join(self.query(name)))
        nd = _Node(stem, items, join, tuple(n.id for n in nodes), cte, count, tuple(names), shared,
                   self.nodes)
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
    from ._remote_columns import _render_nodes
    if isinstance(means, _Grouped) and means.stat == "mean" and not means.vec and not means.nested:
        D = g.design
        src = _render_nodes(D._source, means.nodes)
        sql = _core.sql_text("within", D._dialect, g.G, f"({src})", D._filter,
                             g._sql_key()[0], means.exprs, D._n or 0)
        if sql:
            row = D._query(sql)
            if row.pop("valid").fillna(False).iloc[0]:
                D._remember_n(row["n"].iloc[0])
                return _row_gram(row, means.k)
    z = x - g @ means
    return z.T @ z


def _row_gram(row, k, m=None):
    """The symmetric matrix whose upper triangle, by column, is in the first columns of a row; with m, the k x m matrix
    there. n1, ..., if any: the values present in each column of the factor (of the k, then of the m), of the row's n."""
    v = row.iloc[:, :k * m if m is not None else k * (k + 1) // 2].to_numpy(dtype=float, na_value=np.nan)[0]
    if m is None:
        out = np.empty((k, k))
        j, i = np.tril_indices(k)
        out[i, j] = out[j, i] = v
    else:
        out = v.reshape(m, k).T.copy()
    present = [row.get(f"n{j + 1}", row["n"]).iloc[0] for j in range(k + (m or 0))]
    missing = np.array(present, dtype=float) != float(row["n"].iloc[0])
    out[missing[:k]] = np.nan
    out[:, missing if m is None else missing[k:]] = np.nan
    return out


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
        row = x.g.design._query(_core.sql_text("gram", x.sql, range(1, x.k + 1)))
        x.g._size = int(row["n"].iloc[0])
        out = _row_gram(row, x.k)
        return out[0, 0] if x.vec else out


def _remote_group_diagnostic(g, stat, h):
    """Keep scalar summaries with the grouping. Never retain the edges."""
    from ._groups import _components, _group_sizes

    d = g.design
    if h is not None:
        h._check_design(d)
    key = (g.key, h.key if h is not None else None)
    if stat in g._summaries.get(key, {}):
        return g._summaries[key][stat]
    if h is None and "_metadata" in g.__dict__:
        g._summaries[key] = _group_sizes(g._metadata[1])
        return g._summaries[key][stat]
    df = d._query(_core.sql_text("cells", d._dialect, f"({d._source})", d._filter,
                                 g._sql_key()[0], None if h is None else h._sql_key()[0], stat == "components"))
    if df["bad"].fillna(0).any():
        raise ValueError(_na_msg(g.key if h is None else f"{g.key}` or `{h.key}"))
    if stat == "components":
        a = df["i"].to_numpy(dtype=np.int64)
        b = df["j"].to_numpy(dtype=np.int64)
        ng, nh = int(a.max(initial=0)), int(b.max(initial=0))
        result = _group_sizes(df["ncell"].to_numpy())
        result["components"] = _components(a - 1, b - 1, ng, nh)
    else:
        row = df
        nc = int(row["nc"].iloc[0])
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
