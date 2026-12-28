"""Both sides of a model formula on the same rows (R: r/R/design_matrices.R)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import _formulaic as F
from ._design import Design, _design_in_memory, _evaluate_column


@dataclass(eq=False)
class DesignMatrices:
    """The result of :func:`design_matrices`."""

    x: Any
    y: Any
    ylevels: list | None
    weights: Any
    offset: Any
    model_spec: Any
    na_action: np.ndarray | None

    def __repr__(self) -> str:
        parts = [k for k in ("x", "y", "weights", "offset") if getattr(self, k) is not None]
        return f"<XtX design matrices: {', '.join(parts)} on {self.x.shape[0]} rows>"


def design_matrices(formula: Any, data: Any, *, weights: Any = None, offset: Any = None, subset: Any = None,
                    context: dict | None = None, na_action: str = "drop", ensure_full_rank: bool = True,
                    table: str | None = None, compress: Any = None) -> DesignMatrices:
    """The design matrix, the response, the weights and the offset of a model, on the same rows.

    Parameters
    ----------
    formula
        A formula with a response, as in ``"y ~ x * g"``. Without a response, ``y`` is None.
    data
        A data frame, or a DuckDB connection or Parquet paths, as in :func:`design_matrix`.
    weights, offset
        The name of a column, an expression of the columns (as in ``D.column()``), or, in memory, an array with one
        value per row of `data`.
    subset
        The rows to use: an expression such as ``"x > 0"`` (in SQL for a remote design), or, in memory, an array
        of booleans. The rest is as if `data` had only these rows.
    context, na_action, ensure_full_rank, table, compress
        As in :func:`design_matrix`. A row is dropped when the design, the response, the weights or the offset has
        a missing value.

    Returns
    -------
    An object with the attributes

    * ``x``: the design;
    * ``y``: the response, a vector or, for several columns (``"y1 + y2 ~ x"``), a matrix. A text or categorical
      response is a ``pandas.Categorical``;
    * ``ylevels``: the levels of a categorical response, those present in the rows, else None;
    * ``weights``, ``offset``: vectors, or None;
    * ``model_spec``: formulaic's description of the design;
    * ``na_action``: the positions in `data` of the rows dropped for a missing value, None if there are none.

    With a remote design, ``y``, ``weights`` and ``offset`` are its columns: the rows stay in the database. A
    categorical response is not supported there, and ``na_action`` is None.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 3.0], "x": [1.0, np.nan, 3.0, 5.0], "w": [1.0, 2.0, 1.0, 2.0]})
    >>> m = XtX.design_matrices("y ~ x", d, weights="w")
    >>> m.x.shape, m.y, m.weights, m.na_action
    ((3, 2), array([1., 4., 3.]), array([1., 1., 2.]), array([1]))
    >>> z = XtX.design_products(m.x, y=m.y, w=m.weights, outputs=["xtwx", "xtwy"])
    >>> np.linalg.solve(z["xtwx"], z["xtwy"]).round(4).ravel()
    array([1.3182, 0.4091])
    """
    from ._remote import is_connection
    from ._remote_source import is_parquet_source, parquet_design

    if isinstance(formula, Design) or hasattr(formula, "materialize") or hasattr(formula, "get_model_matrix"):
        raise TypeError("`formula` must be a formula: use design_matrix() to apply a design to new data.")
    remote = {"weights": weights, "offset": offset, "subset": subset, "na_action": na_action,
              "ensure_full_rank": ensure_full_rank, "compress": compress}
    if is_parquet_source(data):
        return parquet_design(formula, data, table=table, make=_remote_matrices, **remote)
    if is_connection(data):
        return _remote_matrices(formula, data, table=table, **remote)
    if table is not None or compress is not None:
        raise ValueError("`table` and `compress` are for remote data.")
    return _local_matrices(formula, data, weights, offset, subset, context, na_action, ensure_full_rank)


def _local_matrices(formula: Any, data: Any, weights: Any, offset: Any, subset: Any, context: dict | None,
                    na_action: str, ensure_full_rank: bool) -> DesignMatrices:
    from formulaic import Formula

    n = _nrow(data)
    values = {k: None if v is None else _row_values(k, v, data, n, context)
              for k, v in (("weights", weights), ("offset", offset))}
    rows = np.arange(n)
    if subset is not None:
        s = _row_values("subset", subset, data, n, context, logical=True)
        rows = np.flatnonzero(s == 1)  # (a missing condition leaves the row out)
        data = _take(data, rows)
        values = {k: None if v is None else v[rows] for k, v in values.items()}
    options = {"na_action": na_action, "ensure_full_rank": ensure_full_rank}
    lhs = getattr(Formula(formula), "lhs", None)
    omit: Any = ()
    if na_action != "ignore":
        missing = np.zeros(len(rows), dtype=bool)
        for k, v in values.items():
            if v is not None:
                missing |= np.isnan(v)
                if na_action == "raise" and np.isnan(v).any():
                    raise ValueError(f"`{k}` has missing values.")
        if lhs is not None:
            missing[F.missing_rows(lhs, data, context, **options)] = True
        omit = np.flatnonzero(missing)
    x = _design_in_memory(formula, data, context, omit=omit, **options)
    kept = np.arange(len(rows))
    if na_action != "ignore":
        if x._src is None:
            raise NotImplementedError("The rows that formulaic kept for this formula could not be found.")
        kept = x._src[1]
    dropped = np.setdiff1d(np.arange(len(rows)), kept, assume_unique=True)
    y = ylevels = None
    if lhs is not None:
        y = _response(lhs, data, context, dropped, ensure_full_rank)
        if isinstance(y, pd.Categorical):
            ylevels = list(y.categories)
    return DesignMatrices(x=x, y=y, ylevels=ylevels, model_spec=x.model_spec,
                          na_action=rows[dropped] if len(dropped) else None,
                          **{k: None if v is None else v[kept] for k, v in values.items()})


def _nrow(data: Any) -> int:
    if isinstance(data, pd.DataFrame):
        return len(data)
    import narwhals as nw

    return len(nw.from_native(data, eager_only=True))


def _take(data: Any, rows: np.ndarray) -> Any:
    if isinstance(data, pd.DataFrame):
        return data.iloc[rows]
    import narwhals as nw

    return nw.from_native(data, eager_only=True)[rows].to_native()


def _row_values(what: str, v: Any, data: Any, n: int, context: dict | None, logical: bool = False) -> np.ndarray:
    """An argument with one value per row of the data, as doubles."""
    if isinstance(v, str):
        return _evaluate_column(v, data, np.arange(n), context)
    if hasattr(v, "to_numpy"):
        v = v.to_numpy(dtype=np.float64, na_value=np.nan) if hasattr(v, "array") and v.dtype.kind in "biuf" else v.to_numpy()
    a = np.asarray(v)
    if a.shape != (n,) or a.dtype.kind not in "biuf" or (logical and not np.all(np.isnan(a) | (a == 0) | (a == 1))):
        raise ValueError(f"`{what}` must be an expression, or an array of {n} {'booleans' if logical else 'numbers'} "
                         "(one per row of the data).")
    return a.astype(np.float64)


def _response(lhs: Any, data: Any, context: dict | None, omit: np.ndarray, ensure_full_rank: bool) -> Any:
    D = _design_in_memory(lhs, data, context, omit=omit, na_action="ignore", ensure_full_rank=ensure_full_rank)
    S = D._structure
    if S is not None and len(S.terms) == 1 and len(S.terms[0].components) == 1 and S.terms[0].components[0].kind == "f":
        c = S.terms[0].components[0]
        codes = np.where((c.codes >= 1) & (c.codes <= len(c.levels)), c.codes - 1, -1)
        return pd.Categorical.from_codes(codes, categories=c.levels).remove_unused_categories()
    Y = np.asarray(D)
    return Y[:, 0].copy() if Y.shape[1] == 1 else Y


def _remote_matrices(formula: Any, con: Any, *, table: str | None = None, _select: str | None = None, weights: Any,
                     offset: Any, subset: Any, **kw: Any) -> DesignMatrices:
    """The same on a database: the design of the rows where nothing is missing, and columns of it."""
    from formulaic import Formula

    from ._remote import _classify, _filter, _no_nul, _quote, _Var, remote_design
    from ._remote_columns import RemoteColumn, column_sql

    if table is None and _select is None:
        raise ValueError("A DuckDB connection needs `table`, the name of a table or view.")
    for k, v in (("table", table), ("weights", weights), ("offset", offset), ("subset", subset)):
        if v is not None and not isinstance(v, str):
            raise TypeError(f"`{k}` must be a string for remote data: the name of a column, or an expression.")
        _no_nul(v, k)
    words = [r[0] for r in con.execute("SELECT keyword_name FROM duckdb_keywords()").fetchall()]
    base = _select if table is None else "SELECT * FROM %s" % _quote(words, [table])[0]
    types = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM ({base}) AS s").fetchall()}

    response = []
    for t in getattr(Formula(formula), "lhs", None) or []:
        v = _classify(t.factors[0].expr, types, words, t.factors[0].eval_method.value == "lookup")
        if len(t.factors) != 1 or v.kind != "numeric":
            raise NotImplementedError(f"The response of a remote design must be numeric: `{t}` is not. For a text column, "
                                      "make a numeric one in a view.")
        response.append(v)
    extra = {k: None if v is None else _Var("numeric", v, sql=column_sql(v, types, words)[0])
             for k, v in (("weights", weights), ("offset", offset))}
    needed = response + [v for v in extra.values() if v is not None]
    where = [_filter(needed, words)] if needed else []
    if subset is not None:
        where.append("CAST((%s) AS BOOLEAN)" % (_quote(words, [subset])[0] if subset in types else subset))
    if where:
        base, table = f"SELECT s.* FROM ({base}) AS s WHERE {' AND '.join(where)}", None
    D = remote_design(formula, con, table, _select=None if table is not None else base, **kw)
    y = None
    if response:
        y = RemoteColumn(D, [v.sql for v in response], (), vec=len(response) == 1, label=[v.expr for v in response])
    w, o = (None if v is None else RemoteColumn(D, [v.sql], (), vec=True, label=[v.expr]) for v in extra.values())
    return DesignMatrices(x=D, y=y, ylevels=None, weights=w, offset=o, model_spec=D._structure.spec,
                          na_action=None)
