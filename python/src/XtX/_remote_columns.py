"""Lazy columns of remote designs: D @ b, row sums and means, diag(X V X'), and their arithmetic, as SQL expressions over the rows (a port of R's column.R).

Kata 6099.

A :class:`RemoteColumn` holds one value per row of a remote design, as a SQL
expression over the rows (the table of the design and the nodes below).
Nothing is read until its values are asked for: ``np.asarray(col)``,
``col.to_numpy()`` and ``col.to_frame()`` run one query over the rows of the
design.  The statements are those of the R package (``D %*% b`` is the core's
``xtx_sqlpred_*()``, as in R's ``xtx_p_mult()``; diag(X V X') is
R's ``xtx_p_quad()``).
"""

from __future__ import annotations

from ._graph import record

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _core
from ._optional import pd
from ._structure import kron_contrasts
from ._remote import _quote, _sql_double, _sql_rlog

_counter = itertools.count(1)


def _stem(prefix: str, types: Any = ()) -> str:
    """The stem of the column names of a new node: unique in the session, and no column of the data (`types`)
    starts with it (of two columns of one name, DuckDB reads the first: a data column named like the node would be
    read in its place). DuckDB matches names regardless of ASCII case, quoted or not: so does the test."""
    while True:
        s = "__xtx_%s%08x" % (prefix, next(_counter))
        if not any(_ascii_lower(c).startswith(s) for c in types):
            return s


def _ascii_lower(s: str) -> str:
    """`s` with ASCII letters in lower case (DuckDB's folding of identifiers)."""
    return s.translate(_LOWER)


_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


@dataclass(frozen=True)
class _Node:
    """Columns computed over the rows of the design: a product X B (its SQL is that of the core's predictor), or
    values computed once (``compute()``).  An immutable value: its id is the stem of the names of its columns."""

    id: str
    items: str  # "expr AS name, ..."
    join: str  # " LEFT JOIN ..." or ""
    deps: tuple = ()
    cte: str | None = None
    count_group: Any = None
    columns: tuple = ()  # generated output names, excluding group count markers
    shared_input: tuple | None = None  # optional (producer id, CTE name, join)


def _render_nodes(source, nodes, required=None):
    """Bind each shared input once, dropping obsolete internal columns in DuckDB."""
    bindings = []
    pending = {}
    trim = required is not None and any(nd.cte for nd in nodes)
    for i, nd in enumerate(nodes):
        cte, join = nd.cte, nd.join
        # A grouped lookup alone needs no extra buffer. Share only if
        # its exact input is already being read on the left in DuckDB.
        if required is not None and i == 1 and nd.shared_input and nd.shared_input[0] == nodes[0].id:
            _, cte, join = nd.shared_input
        if cte:
            bindings.append(f"{cte} AS ({source})")
            table = cte
        else:
            table = f"({source})"
        projection = "s.*"
        if trim:
            if i + 1 < len(nodes) and nodes[i + 1].cte and pending:
                # Direct references, not transitive dependencies. Keep all
                # original keys, filter inputs, and requested group counts.
                refs = required + " " + " ".join(n.items + " " + n.join for n in nodes[i + 1:])
                dead = [name for name in pending if name not in refs]
                drop = [col for name in dead for col in pending.pop(name)]
                if drop:
                    projection += f" EXCLUDE ({', '.join(drop)})"
            pending[nd.id] = nd.columns
        source = f"SELECT {projection}, {nd.items} FROM {table} AS s{join}"
    return f"WITH {', '.join(bindings)} {source}" if bindings else source


def _nodes_used(nodes: tuple, sql: str) -> tuple:
    """The nodes that the SQL names (by the stems of their columns), with the nodes those read."""
    if not nodes:
        return nodes
    keep = [nd.id in sql for nd in nodes]
    if all(keep):
        return nodes
    for i in range(len(nodes) - 1, -1, -1):  # (dependencies come first: one pass from the end)
        if keep[i]:
            for j, nd in enumerate(nodes):
                if nd.id in nodes[i].deps:
                    keep[j] = True
    return tuple(nd for nd, k in zip(nodes, keep) if k)


def _merge_nodes(a: tuple, b: tuple) -> tuple:
    """The nodes of `a`, then those of `b` it does not have."""
    have = {nd.id for nd in a}
    return a + tuple(nd for nd in b if nd.id not in have)


# ----------------------------------------------------------------------------
# X B as SQL (the core's predictor, as R's xtx_sql_predict())
# ----------------------------------------------------------------------------


def _enum_dict(D: Any, col: str) -> list | None:
    """The values of the ENUM type of column `col` (whose position is the code of a level), read once."""
    cache = D.__dict__.setdefault("_enum_dicts", {})
    if col not in cache:
        q = _quote(D._kw, [col])[0]
        rows = D._con.execute(f"SELECT enum_range(s.{q}) FROM ({D._source}) AS s LIMIT 1").fetchall()
        cache[col] = [str(x) for x in rows[0][0]] if rows else None
    return cache[col]


def _parts(D: Any):
    """The levels, contrasts and rows of B of each term of the design, as the core's predictor reads them
    (R's D$sql_terms): L the levels of each factor, C the Kronecker product of the factors' contrasts (the first
    factor varying fastest), cols the 1-based design columns of the term."""
    Ls, Cs, cols = [], [], []
    for t in D._structure.terms:
        if t.count <= 0:
            Ls.append(None)
            Cs.append(None)
            cols.append(None)
            continue
        fac = [c for c in t.components if c.kind == "f"]
        C = kron_contrasts(fac)  # (an index map and its columns, or the table)
        if (C[1] if isinstance(C, tuple) else C.shape[1]) != t.count:
            raise NotImplementedError("a term of this design has columns that remote predictions do not describe.")
        Ls.append([int(c.nrc) for c in fac])
        Cs.append(C)
        cols.append(list(range(t.off + 1, t.off + t.count + 1)))
    return Ls, Cs, cols


def predict_sql(D: Any, B: np.ndarray, select: bool = False) -> tuple:
    """X B for the rows of the source `s` of the design as SQL: one expression per column of B, and the joins
    they read ("" when none).  `select`: B selects columns, and each is the expression of its own term alone."""
    levels, is_enum, dicts = [], [], []
    for v in D._vars:
        if v.kind == "factor":
            levels.append([str(x) for x in v.texts])
            enum = D._types[v.col].startswith("ENUM")
            is_enum.append(enum)
            dicts.append(_enum_dict(D, v.col) if enum else None)
        else:
            levels.append(None)
            is_enum.append(False)
            dicts.append(None)
    Ls, Cs, cols = _parts(D)
    return _core.sql_predict(D._kw, D._desc, levels, is_enum, dicts, Ls, Cs, cols,
                             np.asfortranarray(B, dtype=np.float64), select)


def design_mult(D: Any, B: Any, label: str | None = ".fitted", select: bool = False) -> "RemoteColumn":
    """``D @ B``: a column (K columns for a p x K matrix B), over the rows of the design."""
    b = np.asarray(B)
    if not (np.issubdtype(b.dtype, np.number) or b.dtype == bool):
        raise TypeError("`B` must be a numeric vector or matrix: a remote design multiplies by coefficients, not by "
                        "per-row values (remote rows have no order).")
    if b.ndim not in (1, 2):
        raise ValueError("`B` must be a vector of p coefficients or a p x K matrix.")
    b = b.astype(np.float64)
    vec = b.ndim == 1
    M = b.reshape(-1, 1) if vec else b
    if M.shape[0] != D.p:
        raise ValueError(f"matmul: the design has {D.p} columns, the operand {M.shape[0]} rows.")
    if not np.all(np.isfinite(M)):
        raise ValueError("`B` must be finite.")
    exprs, joins = predict_sql(D, M, select)
    stem = _stem("p", D._types)
    names = [f"{stem}_{j + 1}" for j in range(M.shape[1])]
    node = _Node(stem, ", ".join(f"{e} AS {n}" for e, n in zip(exprs, names)), joins, columns=tuple(names))
    return RemoteColumn(D, ["s.%s" % n for n in names], (node,), vec=vec,
                        label=None if label is None else [label] * M.shape[1])


def design_columns(D: Any) -> "RemoteColumn":
    """The p columns of a remote design (scaled or not) as a matrix column."""
    base = getattr(D, "_base", D)
    # A simple selector needs no p-by-p identity or prediction projection.
    if base is D and base.p and all(v.kind == "numeric" for v in base._vars) and all(
            len(t.components) <= 1 and t.count == 1 for t in base._structure.terms):
        exprs = [base._vars[base._ids[t.components[0].var] - 1].sql if t.components else "CAST(1 AS DOUBLE)"
                 for t in base._structure.terms]
        return RemoteColumn(base, exprs, vec=False)
    X = design_mult(base, np.eye(base.p), None, select=True)
    return X if base is D else D._s * X


# ----------------------------------------------------------------------------
# The column
# ----------------------------------------------------------------------------


def _is_design(x: Any) -> bool:
    """A remote design, scaled or not (`col * D` scales its rows)."""
    from ._remote import RemoteDesign
    from ._remote_scaled import RemoteScaled

    return isinstance(x, (RemoteDesign, RemoteScaled))


def _is_number(x: Any) -> bool:
    return (isinstance(x, (int, float, bool, np.integer, np.floating, np.bool_))
            or (isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype != object and x.dtype.kind in "biuf"))


class RemoteColumn:
    """A lazy SQL expression over the rows of a remote design: one value per row (or ``k`` values, a matrix
    column).

    Made by ``D @ b`` (and ``D @ B`` for a p x K matrix: K columns), ``D.sum(axis=1)``, ``D.mean(axis=1)``,
    :func:`quadratic_diagonal` and ``D.column("y")``.  Arithmetic builds new columns
    (``+ - * / **`` with numbers and with columns of the same design, unary ``-``), and so do numpy's ``exp``,
    ``log`` (R's at zero and below), ``sqrt`` and ``abs``; nothing is read until the values are asked for:

    * ``np.asarray(col)`` or ``col.to_numpy()``: the values, one query over the rows of the design (a vector
      for a column, an n x k matrix for k columns);
    * ``col.to_frame(keep=["id"])``: a data frame, with columns of the data read in the same query.  Remote
      rows have no order: to match the values with other data, keep a key column;
    * ``col[:, j]``: columns of a matrix column (``col[:, None]`` makes one of a vector);
    * ``Z @ b`` (a lazy column), ``Z.T @ X``, ``Z.T @ D``, ``y @ x`` and ``y @ Z`` (arrays, one query each): the
      matrix products of numpy.  :func:`XtX.column_stack` puts columns and the design side by side, and ``D - Z``
      and ``D + Z`` give the columns of the design minus or plus a matrix column;
    * ``col.compute()``: the column computed once, in a projection that later expressions refer to by name.

    Numpy arrays do not combine with a remote column (a value per row, and the rows have no order): use a
    column of the design (``D.column("w")``).  ``repr(col)`` shows the SQL, without reading anything.

    Comparisons (``< <= > >= == !=``, and numpy's ``less``, ``equal``, ...) build *Boolean* columns, combined
    with ``&``, ``|`` and ``~`` (not ``and``, ``or``, ``not``: ``bool(col)`` raises), and so do ``np.isnan``,
    ``np.isinf`` and ``np.isfinite``.  ``np.maximum``, ``np.minimum`` and :func:`XtX.where` select values.  The
    rule for missing values is NumPy's on the values ``to_numpy()`` reads, where SQL NULL is read as NaN: a
    comparison with NaN or NULL is False (``!=``: True), so that a Boolean column is never missing;
    ``np.isnan`` is True for NULL and NaN; ``np.maximum`` and ``np.minimum`` give NaN where either value is
    missing.  (R's remote columns follow R instead: a comparison with ``NA`` is ``NA``.)  A Boolean column reads
    as booleans and enters arithmetic as 0 and 1 (``1 + (x > 0)``; ``(x > 0) + (y > 0)`` is 2 where both hold,
    where numpy adds booleans as a logical or), and it can be used as weights.

    A one-column ``RemoteColumn`` of a design is also accepted where that design takes weights or a response:
    ``D.crossprod(weights=w)``, ``D.T @ y``, ``D.sum(weights=w)``, ``D.mean(weights=w)``,
    ``design_statistic(D, stat, by=, weights=)`` and ``gram_diagonal(D, weights=w)``.  A column of another
    design raises an error.  The database evaluates the column inside the scan, so the residuals of a fit, and
    weights computed from them, are never read.

    Attributes
    ----------
    shape : tuple
        ``(n, k)`` (``(n,)`` for one column made from a vector).
    sql : str
        The statement that reads the values.

    Examples
    --------
    >>> import duckdb, numpy as np, pandas as pd
    >>> import XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0, 6.0], "x": [1.0, 2.0, 3.0, 5.0, 4.0]})
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> D = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer,
    ...                 materializer_params={"table": "d"})
    >>> r = D.column("y") - D @ np.array([0.5, 1.0])
    >>> isinstance(r, XtX.RemoteColumn)
    True
    >>> w = 1 / (1 + abs(r))
    >>> A = D.crossprod(weights=w)
    >>> E = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
    >>> bool(np.allclose(A, E.crossprod(weights=1 / (1 + np.abs(d.y - 0.5 - d.x)))))
    True
    >>> big = (D.column("x") > 2) & (r < 1)
    >>> int(np.sum(np.asarray(big)))
    2
    """

    __array_priority__ = 1000
    __iter__ = None  # (a column is not iterable: its rows are read as a whole)
    __hash__ = object.__hash__

    def __init__(self, design: Any, sql: list, nodes: tuple = (), vec: bool = True, label: list | None = None,
                 lgl: bool = False):
        # (parenthesized, so that expressions compose with any operator)
        self._design = design
        self._sql = ["(%s)" % s for s in sql]
        self._nodes = nodes
        self._vec = bool(vec) and len(sql) == 1
        self._label = label
        self._lgl = lgl  # (Boolean: values 0 and 1 as DOUBLE, never NULL; a comparison, &, |, ~, np.isnan, ...)
        self._key = None  # (SQL text as is, of its own type, for grouping: `by` and group keys)

    @classmethod
    def _raw(cls, design: Any, sql: list, nodes: tuple, vec: bool, label: list | None = None,
             lgl: bool = False) -> "RemoteColumn":
        """A column whose expressions are already parenthesized."""
        out = object.__new__(cls)
        out._design, out._sql, out._nodes, out._vec, out._label = design, list(sql), nodes, bool(vec) and len(sql) == 1, label
        out._lgl = lgl
        out._key = None
        return out

    # -- shape --------------------------------------------------------------
    @property
    def k(self) -> int:
        return len(self._sql)

    @property
    def shape(self) -> tuple:
        return (self._design.n,) if self._vec else (self._design.n, self.k)

    @property
    def ndim(self) -> int:
        return 1 if self._vec else 2

    def __len__(self) -> int:
        return len(self._design)

    # -- SQL ----------------------------------------------------------------
    def _relation(self, sql: str) -> str:
        """The source of the design with the nodes that `sql` (and the filter) name on top, one projection or join
        each, in order."""
        D = self._design
        from ._remote_dialects import DialectConnection

        reads = sql + " " + D._filter
        required = None if isinstance(D._con, DialectConnection) else reads
        return _render_nodes(D._source, _nodes_used(self._nodes, reads), required)

    def _names(self, nm: Any) -> list:
        k = self.k
        if nm is None:
            nm = self._label or ([".value"] if k == 1 else [".value%d" % (j + 1) for j in range(k)])
        nm = [nm] if isinstance(nm, str) else list(nm)
        if len(nm) != k or len(set(nm)) != k:
            raise ValueError(f"`nm` must be {k} distinct names, one per column.")
        return nm

    @property
    def sql(self) -> str:
        """The statement that reads the values (what ``to_numpy()`` runs)."""
        items = ", ".join("CAST(%s AS DOUBLE) AS c%d" % (e, j + 1) for j, e in enumerate(self._sql))
        return "SELECT %s FROM (%s) AS s WHERE %s" % (items, self._relation(" ".join(self._sql)), self._design._filter)

    # -- values -------------------------------------------------------------
    def to_numpy(self) -> np.ndarray:
        """The values, read in one query over every row of the design (a missing value is NaN): for results that
        fit in memory.  A vector (n) for a column made from a vector, an n x k matrix otherwise; of booleans for a
        Boolean column (a comparison).  The rows come in no particular order (see :meth:`to_frame`)."""
        out = self._design._query(self.sql).to_numpy(dtype=np.float64)
        if self._lgl:
            out = out != 0
        return out[:, 0] if self._vec else out

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        out = self.to_numpy()
        return out if dtype is None else out.astype(dtype, copy=False)

    def to_frame(self, keep: Any = None, nm: Any = None) -> pd.DataFrame:
        """A data frame: the columns `keep` of the remote data (a key, to match the rows with other data), then
        the values, named `nm` (by default ``.fitted`` for ``D @ b``, ``.rowsum``, ``.rowmean``, ``.quad``, the
        column name for ``D.column("y")``, else ``.value``)."""
        D = self._design
        nm = self._names(nm)
        keep = [] if keep is None else ([keep] if isinstance(keep, str) else list(keep))
        for c in keep:
            if c not in D._types:
                raise ValueError(f"`keep`: `{c}` is not a column of the remote data.")
            if c in nm:
                raise ValueError(f"`keep`: column `{c}` has the name of the values; rename them with `nm`.")
        q = _quote(D._kw, keep + nm)
        items = ["s.%s" % x for x in q[:len(keep)]]
        val = "(%s <> 0)" if self._lgl else "CAST(%s AS DOUBLE)"
        items += [(val + " AS %s") % (e, x) for e, x in zip(self._sql, q[len(keep):])]
        sql = "SELECT %s FROM (%s) AS s WHERE %s" % (", ".join(items), self._relation(" ".join(self._sql)), D._filter)
        return D._query(sql)

    # -- summaries ----------------------------------------------------------
    def _aggregates(self, what: str) -> pd.DataFrame:
        """Only request the statistic we need. Sum and mean share both
        the raw double sum and the missing-value check with X'y."""
        items = ["COUNT(*) AS n"]
        for j, e in enumerate(self._sql):
            v = f"CAST({e} AS DOUBLE)"
            items.append(f"COALESCE(SUM(CASE WHEN {v} IS NULL OR isnan({v}) THEN 1 ELSE 0 END), 0) AS m{j}")
            if what in ("sum", "mean"):
                items.append(f"COALESCE(SUM({v}), 0) AS s{j}")
            elif what == "min":
                items.append(f"MIN({v}) AS a{j}")
            else:
                items.append(f"MAX({v}) AS b{j}")
        sql = "SELECT %s FROM (%s) AS s WHERE %s" % (", ".join(items), self._relation(" ".join(self._sql)),
                                                     self._design._filter)
        return self._design._query(sql)

    def _summary(self, what: str, axis: Any, dtype: Any, out: Any) -> Any:
        if dtype is not None or out is not None:
            raise TypeError(f"{what}() of a remote column takes only `axis`.")
        if axis is not None:
            if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or not -self.ndim <= axis < self.ndim:
                raise ValueError(f"`axis` must be None or an axis of the column ({self.ndim} dimension"
                                 f"{'s' if self.ndim > 1 else ''}).")
            axis = int(axis) % self.ndim
        if axis == 1:  # (across the columns of a matrix column, per row: a column, no query)
            if what in ("sum", "mean"):
                r = _rowsums(self)
                return r if what == "sum" else r / self.k
            # (one CASE that names each column twice, in the missing-value test and in greatest()/least(): the SQL
            # grows linearly with k, where nesting np.maximum would repeat it)
            d = ["CAST(%s AS DOUBLE)" % e for e in self._sql]
            miss = " OR ".join("NULLIF(%s, %s) IS NULL" % (x, _NAN) for x in d)
            sql = "(CASE WHEN %s THEN %s ELSE %s(%s) END)" % (miss, _NAN, "greatest" if what == "max" else "least",
                                                               ", ".join(d))
            return RemoteColumn(self._design, [sql], self._nodes, vec=True, lgl=self._lgl)
        res = self._aggregates(what).iloc[0]
        n = int(res["n"])
        self._design._remember_n(n)
        m = np.array([float(res["m%d" % j]) for j in range(self.k)])
        col = {"sum": "s", "mean": "s", "min": "a", "max": "b"}[what]
        v = np.array([np.nan if pd.isna(res["%s%d" % (col, j)]) else float(res["%s%d" % (col, j)])
                      for j in range(self.k)])
        per = axis == 0 and not self._vec
        cnt = n if per else n * self.k  # (the values each result is over)
        if what in ("min", "max") and cnt == 0:
            raise ValueError("zero-size array to reduction operation %s which has no identity"
                             % ("minimum" if what == "min" else "maximum"))
        if what in ("sum", "mean"):
            v = np.where(n == 0, 0.0, v)
        v = np.where(m > 0, np.nan, v)  # (a missing value makes the result missing, as numpy's sum and min)
        if not per:
            with np.errstate(invalid="ignore"):
                v = np.array([np.nan if np.isnan(v).any() else (v.sum() if what in ("sum", "mean")
                                                               else v.min() if what == "min" else v.max())])
        if what == "mean":
            if cnt == 0:
                import warnings

                warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=3)
            with np.errstate(invalid="ignore", divide="ignore"):
                v = v / cnt
        if self._lgl and what == "sum":
            v = v.astype(np.int64)
        elif self._lgl and what in ("min", "max"):
            v = v != 0
        return v if per else v[0]

    @record
    def sum(self, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
        """The sum of the values (``np.sum(col)`` calls it): ``axis=None``, of all of them (a number); ``axis=0``,
        of each column (a number for a column made from a vector, k numbers for a matrix column); ``axis=1``, of
        each row of a matrix column: a lazy column.

        ``axis`` None or 0 runs one query over the rows of the design, at each call (nothing is cached).  The
        rules are numpy's on the values that :meth:`to_numpy` reads (SQL NULL read as NaN): a NULL or NaN makes
        the sum NaN (``np.sum``, not ``np.nansum``), as do ``inf`` and ``-inf`` together; no row gives 0.  A
        Boolean column sums to the number of rows where it holds (an integer).  The database adds in its own
        order: the last bits can differ from numpy's.

        Examples
        --------
        >>> import duckdb, numpy as np, pandas as pd
        >>> import XtX
        >>> from formulaic import model_matrix
        >>> con = duckdb.connect()
        >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1.0, 1.0), (2.0, 4.0), (3.0, NULL)) t(y, x)")
        >>> D = model_matrix("~ y", con, materializer=XtX.FormulaicMaterializer,
        ...                 materializer_params={"table": "d"})
        >>> y, x = D.column("y"), D.column("x")
        >>> float(y.sum()), float(np.mean(y)), float(y.min()), float(np.max(2 * y))
        (6.0, 2.0, 1.0, 6.0)
        >>> float(x.sum())  # (x is NULL in a row: NaN, as np.sum)
        nan
        >>> int((y > 1).sum()), float(XtX.where(np.isnan(x), 0.0, x).sum())
        (2, 5.0)
        """
        return self._summary("sum", axis, dtype, out)

    @record
    def mean(self, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
        """The mean of the values (``np.mean(col)`` calls it): the sum (see :meth:`sum`, the same rules and one
        query) over the number of values.  No row gives NaN, with numpy's ``RuntimeWarning``."""
        return self._summary("mean", axis, dtype, out)

    @record
    def min(self, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
        """The smallest value (``np.min(col)`` calls it), with the axes and the single query of :meth:`sum`: NaN if
        a value is NULL or NaN (as ``np.min``); no row raises ``ValueError``, as numpy does."""
        return self._summary("min", axis, dtype, out)

    @record
    def max(self, axis: Any = None, dtype: Any = None, out: Any = None) -> Any:
        """The largest value (``np.max(col)`` calls it), with the rules of :meth:`min`."""
        return self._summary("max", axis, dtype, out)

    # -- columns ------------------------------------------------------------
    def __getitem__(self, key: Any) -> "RemoteColumn":
        if not (isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], slice) and key[0] == slice(None)):
            raise IndexError("Remote rows have no order: a remote column selects only columns, with `col[:, j]`; "
                             "select rows of the design instead.")
        j = key[1]
        k = self.k
        if j is None and self._vec:  # (`y[:, None]`: a matrix of one column, as in numpy)
            return RemoteColumn._raw(self._design, self._sql, self._nodes, False, self._label, self._lgl)
        if isinstance(j, (int, np.integer)):
            if not -k <= j < k:
                raise IndexError("Column index out of range.")
            sel, vec = [int(j) % k], True
        else:
            arr = np.arange(k)[j] if isinstance(j, slice) else np.asarray(j)
            if arr.dtype == bool:
                if arr.shape != (k,):
                    raise IndexError("A logical index needs one value per column.")
                arr = np.arange(k)[arr]
            if arr.size and (arr.min() < -k or arr.max() >= k):
                raise IndexError("Column index out of range.")
            sel, vec = [int(x) % k for x in arr], False
        if not sel:
            raise IndexError("A remote column keeps at least one column.")
        lab = None if self._label is None else [self._label[i] for i in sel]
        return RemoteColumn._raw(self._design, [self._sql[i] for i in sel], self._nodes, vec, lab, self._lgl)

    def compute(self) -> "RemoteColumn":
        """The column computed once, in a projection: later expressions refer to its values by name instead of
        repeating its SQL (an iterative computation keeps its SQL small this way), and each query that reads them
        computes them once per row.  Nothing is created in the database and no statement is run.  Columns computed
        separately combine with each other and with the other columns of their design."""
        used = _nodes_used(self._nodes, " ".join(self._sql))
        stem = _stem("f", self._design._types)
        names = [f"{stem}_{j + 1}" for j in range(self.k)]
        node = _Node(stem, ", ".join("%s AS %s" % (e, n) for e, n in zip(self._sql, names)), "",
                     tuple(nd.id for nd in used), columns=tuple(names))
        return RemoteColumn(self._design, ["s.%s" % n for n in names], used + (node,), self._vec, self._label,
                            self._lgl)

    # -- arithmetic ---------------------------------------------------------
    def _operand(self, x: Any) -> tuple:
        """The SQL of an operand (one entry per column), its nodes and whether it is a vector (or a number)."""
        if isinstance(x, RemoteColumn):
            if x._design is not self._design:
                raise ValueError("Columns of different remote designs cannot be combined (a subset or a design "
                                 "made again from the same data is another design: make the columns again on it).")
            return x._sql, x._nodes, x._vec
        if _is_number(x):
            return [_sql_double(float(x))], (), True
        raise TypeError("Remote columns combine only with numbers and other columns of the same design (an array "
                        "has a value per row, and remote rows have no order: use a column, `D.column(...)`).")

    def _binary(self, op: str, a: Any, b: Any) -> "RemoteColumn":
        """`a op b`, either a number: R's Ops.design_column, with NumPy's rules for comparisons, np.minimum and
        np.maximum (see _sql_cmp() and _sql_ext())."""
        sa, na, va = self._operand(a)
        sb, nb, vb = self._operand(b)
        nodes = _merge_nodes(_merge_nodes(self._nodes, na), nb)
        k = max(len(sa), len(sb))
        if len(sa) not in (1, k) or len(sb) not in (1, k):
            raise ValueError("Remote columns with different numbers of columns.")
        sa = sa * k if len(sa) == 1 else sa
        sb = sb * k if len(sb) == 1 else sb
        lgl = False
        if op == "**":
            sql = [_sql_pow(x, y, None if isinstance(b, RemoteColumn) else b) for x, y in zip(sa, sb)]
        elif op in _CMP:
            sql, lgl = [_sql_cmp(op, x, y) for x, y in zip(sa, sb)], True
        elif op in ("&", "|"):
            _logical(a, b)
            sql, lgl = ["(%s * %s)" % (x, y) if op == "&" else "greatest(%s, %s)" % (x, y) for x, y in zip(sa, sb)], True
        elif op in ("greatest", "least"):
            sql = [_sql_ext(op, x, y) for x, y in zip(sa, sb)]
            # (of two Boolean operands, never missing: Boolean, as numpy's maximum of booleans)
            lgl = all((isinstance(v, RemoteColumn) and v._lgl) or isinstance(v, (bool, np.bool_)) for v in (a, b))
        else:
            sql = ["(%s %s %s)" % (x, op, y) for x, y in zip(sa, sb)]
        return RemoteColumn(self._design, sql, nodes, vec=va and vb, lgl=lgl)

    def _unary(self, f: Any) -> "RemoteColumn":
        return RemoteColumn(self._design, [f(s) for s in self._sql], self._nodes, vec=self._vec)

    @record
    def __add__(self, o: Any) -> "RemoteColumn":
        if _is_design(o):  # (`col + D`: the design gives its columns)
            return NotImplemented
        return self._binary("+", self, o)

    def __radd__(self, o: Any) -> "RemoteColumn":
        return self._binary("+", o, self)

    @record
    def __sub__(self, o: Any) -> "RemoteColumn":
        if _is_design(o):  # (`col - D`: the design gives its columns)
            return NotImplemented
        return self._binary("-", self, o)

    def __rsub__(self, o: Any) -> "RemoteColumn":
        return self._binary("-", o, self)

    @record
    def __mul__(self, o: Any) -> "RemoteColumn":
        from ._remote_groups import RemoteGroups

        if _is_design(o) or isinstance(o, RemoteGroups):  # the right operand scales its rows
            return NotImplemented
        return self._binary("*", self, o)

    def __rmul__(self, o: Any) -> "RemoteColumn":
        return self._binary("*", o, self)

    @record
    def __truediv__(self, o: Any) -> "RemoteColumn":
        if _is_design(o):
            return NotImplemented
        return self._binary("/", self, o)

    def __rtruediv__(self, o: Any) -> "RemoteColumn":
        return self._binary("/", o, self)

    @record
    def __pow__(self, o: Any) -> "RemoteColumn":
        return self._binary("**", self, o)

    def __rpow__(self, o: Any) -> "RemoteColumn":
        return self._binary("**", o, self)

    def __neg__(self) -> "RemoteColumn":
        return self._unary(lambda s: "(-%s)" % s)

    def __pos__(self) -> "RemoteColumn":
        return self._unary(lambda s: s)

    def __abs__(self) -> "RemoteColumn":
        return self._unary(lambda s: "abs(%s)" % s)

    # -- matrix products -----------------------------------------------------
    def _same_design(self, o: Any) -> None:
        if o._design is not self._design:
            self._operand(o)  # (the error)

    @record
    def __matmul__(self, o: Any) -> Any:
        """The products of the n x k matrix of the values, as numpy computes them: ``Z @ b`` (b a vector of k
        numbers, or a k x m matrix) is a lazy column; ``y @ x`` and ``y @ Z``, y a vector, are y'x and y'Z, one
        query.  The products of two matrices are ``Z.T @ X``."""
        if isinstance(o, RemoteColumn):
            if not self._vec:
                raise ValueError("matmul: the product of two remote columns is `Z.T @ X`.")
            self._same_design(o)
            out = _products(self, o)[0]
            return float(out[0]) if o._vec else out
        if _is_design(o):
            if not self._vec:
                raise ValueError("matmul: the product of columns with a design is `Z.T @ D`.")
            return o.T @ self
        if self._vec:
            raise TypeError("`y @ x` with a vector of remote values takes another column of the design; to multiply "
                            "by a number, use `*`.")
        b = np.asarray(o)
        if b.dtype.kind not in "biuf" or b.ndim not in (1, 2):
            raise TypeError("`Z @ b`: b must be a numeric vector or matrix with one value (row) per column of Z.")
        if b.shape[0] != self.k or 0 in b.shape:
            raise ValueError(f"matmul: the column has {self.k} columns, the operand {b.shape[0]} rows.")
        b = b.astype(np.float64)
        if not np.all(np.isfinite(b)):
            raise ValueError("`b` must be finite.")
        z = self.compute() if b.ndim == 2 and b.shape[1] > 1 else self  # (each column in several products)
        sql = [" + ".join("%s * %s" % (e, _sql_double(float(v))) for e, v in zip(z._sql, bj))
               for bj in b.reshape(self.k, -1).T]
        return RemoteColumn(self._design, sql, z._nodes, vec=b.ndim == 1)

    @property
    def T(self) -> Any:
        """The transpose, for products: ``Z.T @ X`` and ``Z.T @ D``.  Of a vector, the vector, as in numpy."""
        return self if self._vec else RemoteColumnT(self)

    # -- comparisons and Boolean columns -------------------------------------
    # NumPy's rules on the values to_numpy() reads (NULL read as NaN): a comparison with NaN or NULL is False
    # (True for !=); the result is a Boolean column, never NULL, 0 or 1 in arithmetic.
    def __lt__(self, o: Any) -> "RemoteColumn":
        return self._binary("<", self, o)

    def __le__(self, o: Any) -> "RemoteColumn":
        return self._binary("<=", self, o)

    def __gt__(self, o: Any) -> "RemoteColumn":
        return self._binary(">", self, o)

    def __ge__(self, o: Any) -> "RemoteColumn":
        return self._binary(">=", self, o)

    def __eq__(self, o: Any) -> "RemoteColumn":  # type: ignore[override]
        return self._binary("==", self, o)

    def __ne__(self, o: Any) -> "RemoteColumn":  # type: ignore[override]
        return self._binary("!=", self, o)

    def __and__(self, o: Any) -> "RemoteColumn":
        return self._binary("&", self, o)

    def __rand__(self, o: Any) -> "RemoteColumn":
        return self._binary("&", o, self)

    def __or__(self, o: Any) -> "RemoteColumn":
        return self._binary("|", self, o)

    def __ror__(self, o: Any) -> "RemoteColumn":
        return self._binary("|", o, self)

    def __invert__(self) -> "RemoteColumn":
        _logical(self)
        return RemoteColumn(self._design, ["(1 - %s)" % s for s in self._sql], self._nodes, vec=self._vec, lgl=True)

    def _test(self, f: str) -> "RemoteColumn":
        """np.isnan (f "isnan": NULL too, as NULL reads as NaN), np.isinf, np.isfinite: a Boolean column."""
        miss = "TRUE" if f == "isnan" else "FALSE"
        return RemoteColumn(self._design, ["CAST(COALESCE(%s(CAST(%s AS DOUBLE)), %s) AS DOUBLE)" % (f, s, miss)
                                           for s in self._sql], self._nodes, vec=self._vec, lgl=True)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc in _BINARY and len(inputs) == 2:
            return self._binary(_BINARY[ufunc], *inputs)
        if len(inputs) == 1 and inputs[0] is self:
            if ufunc in (np.isnan, np.isinf, np.isfinite):
                return self._test(ufunc.__name__)
            if ufunc in (np.logical_not, np.invert):
                return ~self
            if ufunc is np.exp:
                return self._unary(lambda s: "exp(%s)" % s)
            if ufunc is np.sqrt:
                return self._unary(lambda s: "sqrt(%s)" % s)
            if ufunc is np.absolute:
                return abs(self)
            if ufunc is np.negative:
                return -self
            if ufunc is np.positive:
                return +self
            if ufunc is np.log:  # (R's log: -Inf at 0, NaN below, where DuckDB's ln() raises)
                return self._unary(lambda s: _sql_rlog("CAST(%s AS DOUBLE)" % s))
        return NotImplemented

    def __bool__(self) -> bool:
        raise TypeError("the truth value of a remote column is undefined (its values are read with to_numpy(); "
                        "combine comparisons with & and |, not `and` and `or`).")

    def __repr__(self) -> str:
        D = self._design
        shown = self._sql[:3]
        pre = [("%s: " % lab) for lab in self._label[:3]] if self._label else [""] * len(shown)
        body = ["  %s%s" % (p, s if len(s) <= 70 else s[:67] + "...") for p, s in zip(pre, shown)]
        if self.k > 3:
            body.append("  ... (%d more)" % (self.k - 3))
        kind = ", Boolean" if self._lgl else ""
        return "\n".join(["<RemoteColumn: %d x %d%s, on <%s>>" % (D.n, self.k, kind, type(D._con).__name__)] + body)


_BINARY = {np.add: "+", np.subtract: "-", np.multiply: "*", np.true_divide: "/", np.power: "**",
           np.less: "<", np.less_equal: "<=", np.greater: ">", np.greater_equal: ">=", np.equal: "==",
           np.not_equal: "!=", np.logical_and: "&", np.logical_or: "|", np.bitwise_and: "&", np.bitwise_or: "|",
           np.maximum: "greatest", np.minimum: "least"}
_CMP = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "=", "!=": "="}
_NAN = "CAST('NaN' AS DOUBLE)"


def _sql_cmp(op: str, a: str, b: str) -> str:
    """A comparison with NumPy's rules, 0 or 1 as DOUBLE: False where either side is NaN or NULL (DuckDB orders NaN
    above every number, with NaN = NaN, and a comparison with NULL is NULL), True there for !=."""
    t = "COALESCE(NULLIF(CAST(%s AS DOUBLE), %s) %s NULLIF(CAST(%s AS DOUBLE), %s), FALSE)" % (a, _NAN, _CMP[op], b, _NAN)
    return "CAST(%s%s AS DOUBLE)" % ("NOT " if op == "!=" else "", t)


def _sql_ext(fun: str, a: str, b: str) -> str:
    """np.maximum / np.minimum (DuckDB's greatest / least): NaN where either side is NaN or NULL, as NumPy (greatest()
    and least() skip NULL, and least() skips NaN)."""
    return ("(CASE WHEN NULLIF(CAST({a} AS DOUBLE), {n}) IS NULL OR NULLIF(CAST({b} AS DOUBLE), {n}) IS NULL "
            "THEN {n} ELSE {f}(CAST({a} AS DOUBLE), CAST({b} AS DOUBLE)) END)").format(a=a, b=b, n=_NAN, f=fun)


def _logical(*xs: Any) -> None:
    """&, | and ~ combine Boolean columns (comparisons, np.isnan, ...) and True or False."""
    for x in xs:
        if not ((isinstance(x, RemoteColumn) and x._lgl) or isinstance(x, (bool, np.bool_))):
            raise TypeError("&, | and ~ combine Boolean remote columns (comparisons such as `col > 0`) and True or "
                            "False; for a numeric column, compare it first (`col != 0`).")


def _sql_pow(a: str, b: str, e2: Any) -> str:
    """x ** y with R's R_pow() where DuckDB's pow() differs (xtx_sql_pow()): x ** 0 and 1 ** y are 1 for any x and
    y (NA and NaN included), and a negative base with an infinite power, or -Inf with a power that is not an
    integer, gives NaN.  A power that is a nonzero integer needs none of this."""
    if (e2 is not None and _is_number(e2) and math.isfinite(float(e2)) and float(e2) != 0
            and float(e2) == round(float(e2))):
        # Only duplicate a double column reference, never arbitrary SQL.
        if float(e2) == 2 and re.fullmatch(r"[(]*CAST[(]s[.][a-zA-Z_][a-zA-Z0-9_]* AS DOUBLE[)][)]*", a):
            return f"({a} * {a})"
        return "pow(%s, %s)" % (a, b)
    return ("(CASE WHEN {b} = 0 OR {a} = 1 THEN CAST(1 AS DOUBLE) "
            "WHEN {a} < 0 AND (isinf(CAST({b} AS DOUBLE)) OR (isinf(CAST({a} AS DOUBLE)) AND {b} <> floor({b}))) "
            "THEN CAST('NaN' AS DOUBLE) ELSE pow({a}, {b}) END)").format(a=a, b=b)


class RemoteColumnT:
    """The transpose of a matrix column: ``Z.T @ X``, ``Z.T @ y``, ``Z.T @ D``."""

    __array_ufunc__ = None

    def __init__(self, column: RemoteColumn):
        self._column = column

    @property
    def T(self) -> RemoteColumn:
        return self._column

    @property
    def shape(self) -> tuple:
        return self._column.shape[::-1]

    ndim = 2

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.asarray(self._column.to_numpy(), dtype=dtype).T

    def __repr__(self) -> str:
        return "Transpose of " + repr(self._column)

    @record
    def __matmul__(self, o: Any) -> np.ndarray:
        """Z'X, k x m (Z'y, k values), in one query: ``o`` columns of the same design, or the design (scaled or
        not).  A missing value in a column makes its products NaN, as in numpy."""
        Z = self._column
        if isinstance(o, RemoteColumn):
            Z._same_design(o)
            out = _products(Z, None if o is Z else o)
            return out[:, 0] if o._vec else out
        if _is_design(o):
            return np.asarray(o.T @ Z).T
        raise TypeError("`Z.T @ X`: X must be a column of the same design or the design (an array has a value per row, "
                        "and remote rows have no order).")


def _product_columns(sql: list) -> tuple:
    """Keep each repeatable expression once and remember the original order."""
    if len(set(sql)) == len(sql):
        return sql, None
    positions, keep, index = {}, [], []
    for e in sql:
        if e not in positions or not _core.sql_repeatable(e):
            positions[e] = len(keep)
            keep.append(e)
        index.append(positions[e])
    return keep, index


def _products(x: RemoteColumn, y: RemoteColumn | None = None) -> np.ndarray:
    """X'Y (X'X without y) of columns of a design, k x m, from one query (R's xtx_column_products())."""
    # Deduplicate each operand independently. Mirroring x_i * (w * x_j)
    # can change which intermediate products overflow.
    left, rows = _product_columns(x._sql)
    right, cols = ([], rows) if y is None else _product_columns(y._sql)
    D, k = x._design, len(left)
    original = left + right
    z = RemoteColumn._raw(D, original,
                          x._nodes if y is None else _merge_nodes(x._nodes, y._nodes), False).compute()
    v = ["CAST(%s AS DOUBLE)" % e for e in z._sql]
    off = 0 if y is None else k
    m = len(v) - off
    ij = [(i, j) for j in range(m) for i in range(k) if y is not None or i <= j]
    # Only exact expressions from the design filter are known present.
    present = {f"({a.sql})" for a in D._vars if a.kind == "numeric"}
    unit = [e == "(CAST(1 AS DOUBLE))" for e in original]
    nullable = [not one and e not in present for one, e in zip(unit, original)]

    def aggregate(i, j):
        if unit[i] and unit[j]:
            return "COUNT(*)"
        value = v[j] if unit[i] else v[i] if unit[j] else f"{v[i]} * {v[j]}"
        return f"COALESCE(SUM({value}), 0)"

    items = [f"{aggregate(i, j + off)} AS p{q}" for q, (i, j) in enumerate(ij)]
    items += ["COUNT(*) - COUNT(%s) AS n%d" % (e, j) for j, e in enumerate(v) if nullable[j]]
    count_slot = next((f"p{q}" for q, (i, j) in enumerate(ij) if unit[i] and unit[j + off]), None)
    if count_slot is None and D._n is None:
        items.append("COUNT(*) AS __xtx_rows")
        count_slot = "__xtx_rows"
    counts = [nd for nd in z._nodes if nd.count_group is not None]
    items.extend(f"COALESCE(MAX(s.{nd.id}_ng), 0) AS {nd.id}_ng" for nd in counts)
    res = D._query("SELECT %s FROM (%s) AS s WHERE %s" % (", ".join(items), z._relation(" ".join(v)),
                                                          D._filter)).iloc[0]

    if count_slot is not None:
        D._remember_n(res[count_slot])
    for nd in counts:
        nd.count_group._size = int(res[f"{nd.id}_ng"])
    miss = [nullable[j] and res["n%d" % j] > 0 for j in range(len(v))]
    out = np.zeros((k, m))
    for q, (i, j) in enumerate(ij):
        s = np.nan if miss[i] or miss[j + off] else float(res["p%d" % q])
        out[i, j] = s
        if y is None:
            out[j, i] = s
    if rows is not None or cols is not None:
        return out[np.ix_(rows if rows is not None else range(k), cols if cols is not None else range(m))]
    return out


@record
def column_stack(tup: Any) -> Any:
    """Columns side by side: :func:`numpy.column_stack` for remote columns.

    With a :class:`RemoteColumn` or a remote design (scaled or not) in ``tup``, all must be columns of the same
    design: the result is a lazy column with the columns of each, in order, and nothing is read.  Without one, this
    is ``np.column_stack(tup)``, which gives a design in memory by its dense matrix.  (A function rather than
    ``np.column_stack`` itself, which would read the values.)

    Parameters
    ----------
    tup : sequence of RemoteColumn, RemoteDesign, RemoteScaled, or of array_like
        Vectors, matrix columns and designs.

    Returns
    -------
    RemoteColumn or numpy.ndarray

    Examples
    --------
    >>> import duckdb, numpy as np, pandas as pd
    >>> import XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, 2.0, 3.0, 5.0]})
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> D = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
    >>> Z = XtX.column_stack([D, D.column("y")])
    >>> Z.shape
    (4, 3)
    >>> Z.T @ Z
    array([[ 4., 11., 10.],
           [11., 39., 32.],
           [10., 32., 30.]])
    >>> E = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
    >>> bool(np.allclose(XtX.column_stack([E, d["y"]]).T @ XtX.column_stack([E, d["y"]]), Z.T @ Z))
    True
    """
    from ._numpy import unwrap

    xs = [unwrap(x) for x in tup]
    if not any(isinstance(x, RemoteColumn) or _is_design(x) for x in xs):
        return np.column_stack(xs)
    # Repeated designs share their factor projection and its column names.
    projected = {}
    cols = []
    for x in xs:
        if _is_design(x):
            if id(x) not in projected or hasattr(x, "_base"):
                projected[id(x)] = design_columns(x)
            x = projected[id(x)]
        cols.append(x)
    first = next(x for x in cols if isinstance(x, RemoteColumn))
    nodes: tuple = ()
    for x in cols:
        if not isinstance(x, RemoteColumn):
            raise TypeError("column_stack() of remote columns takes only columns of one remote design and the design.")
        first._operand(x)  # (checks the design)
        nodes = _merge_nodes(nodes, x._nodes)
    return RemoteColumn._raw(first._design, [e for x in cols for e in x._sql], nodes, False)


def where(condition: Any, x: Any, y: Any) -> Any:
    """``x`` where ``condition`` holds, ``y`` elsewhere: :func:`numpy.where` for remote columns.

    With a :class:`RemoteColumn` among the arguments, ``condition`` must be a Boolean column (a comparison, or
    comparisons combined with ``&``, ``|`` and ``~``), and ``x`` and ``y`` columns of the same design or numbers.
    The result is a lazy column (a SQL ``CASE``): nothing is read.  A Boolean column is never missing, so each
    row takes ``x`` or ``y``; a missing value of the branch it takes is missing (NaN once read), as with numpy.
    A numeric column is not a condition: compare it first (``col != 0``).  Without a remote column, this is
    ``np.where(condition, x, y)``.  (A function rather than ``np.where`` itself, so that numpy functions that do
    not know remote columns still read their values.)

    Parameters
    ----------
    condition : RemoteColumn or array_like
        A Boolean column.
    x, y : RemoteColumn, float or array_like
        The values where ``condition`` is True and where it is False.

    Returns
    -------
    RemoteColumn or numpy.ndarray

    Examples
    --------
    >>> import duckdb, numpy as np, pandas as pd
    >>> import XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"y": [1.0, -2.0, 4.0, -3.0], "x": [1.0, 2.0, 3.0, 5.0]})
    >>> con = duckdb.connect()
    >>> _ = con.execute("CREATE TABLE d AS SELECT * FROM d")
    >>> D = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer,
    ...                 materializer_params={"table": "d"})
    >>> y = D.column("y")
    >>> pos = XtX.where(y > 0, y, 0.0)
    >>> np.sort(pos.to_numpy()).tolist()
    [0.0, 0.0, 1.0, 4.0]
    >>> XtX.where(np.array([True, False]), 1.0, 2.0).tolist()
    [1.0, 2.0]
    """
    if not any(isinstance(a, RemoteColumn) for a in (condition, x, y)):
        return np.where(condition, x, y)
    if not (isinstance(condition, RemoteColumn) and condition._lgl):
        raise TypeError("`condition` must be a Boolean remote column (a comparison such as `col > 0`); for a numeric "
                        "column, compare it first (`col != 0`).")
    c = condition
    sx, nx, vx = c._operand(x)
    sy, ny, vy = c._operand(y)
    k = max(c.k, len(sx), len(sy))
    if any(len(v) not in (1, k) for v in (c._sql, sx, sy)):
        raise ValueError("Remote columns with different numbers of columns.")
    sc, sx, sy = (v * k if len(v) == 1 else v for v in (c._sql, sx, sy))
    lgl = all((isinstance(v, RemoteColumn) and v._lgl) or isinstance(v, (bool, np.bool_)) for v in (x, y))
    sql = ["(CASE WHEN %s <> 0 THEN CAST(%s AS DOUBLE) ELSE CAST(%s AS DOUBLE) END)" % t for t in zip(sc, sx, sy)]
    return RemoteColumn(c._design, sql, _merge_nodes(_merge_nodes(c._nodes, nx), ny), vec=c._vec and vx and vy,
                        lgl=lgl)


# ----------------------------------------------------------------------------
# The columns a design makes
# ----------------------------------------------------------------------------

_NUMERIC = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
            "UHUGEINT", "FLOAT", "DOUBLE", "DECIMAL", "REAL", "BOOLEAN")


def design_column(D: Any, column: str) -> RemoteColumn:
    """A column of the remote data of the design, as a double (numeric and boolean columns), or an expression of its
    columns, over the rows of the design (its filter).

    A string that is not a column name goes first through the translator that formula terms use (numeric columns,
    ``+ - * / **``, ``log`` (the natural log, R's at zero and below), ``exp``, ``sqrt``, ``abs``, ``np.<fn>``,
    ``I()`` and numbers: R's ``with(D, expr)``).  Only a string the translator cannot translate is used as SQL
    text, as SQL computes it (there ``log()`` is DuckDB's, base 10), cast to DOUBLE: a SQL comparison such as
    ``"x > 0"`` is 0 or 1 (NULL where an operand is), a numeric column like any other, not a Boolean one.  As a
    grouping key (``by``) the text keeps its own type (strings, exact integers)."""
    from ._remote import _no_nul

    if not isinstance(column, str):
        raise TypeError("`column` must be a column of the table, or an expression of its columns (a string).")
    _no_nul(column, "column")
    sql, label, key = column_sql(column, D._types, D._kw)
    out = RemoteColumn(D, [sql], (), vec=True, label=label)
    out._key = key
    return out


def column_sql(column: str, types: dict, kw: list | None) -> tuple[str, list | None, str | None]:
    """The SQL of a column or of an expression, as a double; its label; and SQL text as is, to group by."""
    from ._remote import _Translator

    if column in types:
        if types[column].split("(")[0] not in _NUMERIC:
            raise ValueError(f"column `{column}` is not numeric ({types[column]}).")
        return "CAST(s.%s AS DOUBLE)" % _quote(kw, [column])[0], [column], None
    try:
        return _Translator(types, kw)(column), None, None
    except NotImplementedError:  # (includes _Untranslatable: no translation, so SQL text)
        return "CAST((%s) AS DOUBLE)" % column, None, "(%s)" % column


def row_sums(D: Any, mean: bool = False) -> RemoteColumn:
    """The sums (or means) of the columns of the design, per row: ``D @ 1`` (``D @ (1 / p)``)."""
    b = np.full(D.p, 1.0 / D.p if mean else 1.0)
    return design_mult(D, b, ".rowmean" if mean else ".rowsum")


def _rowsums(x: RemoteColumn) -> RemoteColumn:
    """The sum of the columns of a column (R's xtx_c_rowsums())."""
    return RemoteColumn(x._design, ["(%s)" % " + ".join(x._sql)], x._nodes, vec=True)


def quadratic_column(D: Any, V: Any, scale: RemoteColumn | None = None) -> RemoteColumn:
    """diag(X V X') of a remote design as a column (R's xtx_p_quad()).

    With S = (V + V') / 2 the symmetric part of V and S = sum_j l_j u_j u_j' its eigendecomposition, x'Vx is
    sum_j l_j (x'u_j)^2: the squares of one product X L, added for the positive eigenvalues and subtracted for the
    negative ones (V need not be positive semi-definite).
    """
    V = np.asarray(V, dtype=np.float64)
    if V.shape != (D.p, D.p):
        raise ValueError(f"`V` must be {D.p} x {D.p}.")
    if not np.all(np.isfinite(V)):
        raise ValueError("`V` must be finite.")
    out = _quad(D, V, scale)
    out._label = [".quad"]
    return out


def _quad(D: Any, V: np.ndarray, scale: RemoteColumn | None = None) -> RemoteColumn:
    """diag(X V X'), or with a row scale s diag(S X V X' S): the products X L are scaled before they are squared
    (s^2 could overflow where (s x'u)^2 does not)."""
    zero = RemoteColumn(D, ["CAST(0 AS DOUBLE)"], (), vec=True)
    if scale is not None:  # (a missing scale stays missing)
        zero = zero * scale
    if V.shape[1] == 0:
        return zero
    # Bound the spectrum before symmetrizing and restore scale after sqrt.
    factor = 2.**512 if np.max(np.abs(V)) >= np.finfo(float).max / max(2, len(V)) else 1.
    if factor != 1.:
        V = V / factor
    w, U = np.linalg.eigh((V + V.T) / 2)
    w, U = w[::-1], U[:, ::-1]  # (decreasing, as R's eigen())
    pos = np.flatnonzero(w > 0)
    neg = np.flatnonzero(w < 0)
    keep = np.concatenate([pos, neg])
    if not keep.size:
        return zero
    L = U[:, keep] * (np.sqrt(np.abs(w[keep])) * np.sqrt(factor))
    P = design_mult(D, L, None)
    if scale is not None:
        P = scale * P
    P2 = P * P
    if not neg.size:
        return _rowsums(P2)
    qn = _rowsums(P2[:, len(pos) + np.arange(len(neg))])
    if not pos.size:
        return -qn
    return _rowsums(P2[:, np.arange(len(pos))]) - qn
