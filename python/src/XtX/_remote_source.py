"""Sources of remote designs beyond a table or a query (Parquet paths), and design_moments() on remote designs.

Kata e711.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np


def is_parquet_source(data: Any) -> bool:
    """Is `data` Parquet paths: a path (a string or ``os.PathLike``, globs allowed) or a non-empty list or
    tuple of them?"""
    def one(x: Any) -> bool:
        return isinstance(x, (str, os.PathLike))

    if isinstance(data, (list, tuple)):
        return len(data) > 0 and all(one(x) for x in data)
    return one(data)


def _quote_string(s: str) -> str:
    return "'%s'" % s.replace("'", "''")


def parquet_design(formula: Any, paths: Any, *, table: str | None = None, sql: str | None = None, **kw: Any):
    """A remote design on Parquet files: see :func:`XtX.design_matrix`.

    Like R, a private in-memory DuckDB connection reads the files with
    ``read_parquet([...])`` (the statement ``SELECT * FROM read_parquet([...])``);
    the design owns it, and it is closed when the design is garbage collected.
    """
    from ._remote import remote_design

    if table is not None or sql is not None:
        raise ValueError("Give `table` or `sql` only with a connection.")
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover
        raise ImportError("remote designs need duckdb: pip install XtX[remote]") from e
    ps = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ps = [os.fspath(p) for p in ps]
    con = duckdb.connect()
    try:
        select = "SELECT * FROM read_parquet([%s])" % ", ".join(_quote_string(p) for p in ps)
        return remote_design(formula, con, sql=select, **kw)
    except BaseException:
        con.close()
        raise


def remote_moments(D: Any, z: Any, w: Any = None, centered: bool = True) -> dict[str, Any]:
    """design_moments() of a remote design: R's remote path, from the database.

    ``z`` and ``w`` are a column or a SQL expression of the table, or a column of the design.  Returns
    ``xtx``, ``xty`` (a vector), ``yty``, ``n`` (the rows used), ``sumw`` (the
    sum of the weights; NaN if one is missing) and, with ``centered``,
    ``sumy`` (sum(w z)) and ``tss`` (sum(w (z - zbar)^2), zbar = sumy / sumw),
    which is a second scan, around that mean.
    """
    from . import _core
    from ._remote import _sql_double

    from ._remote_columns import RemoteColumn

    if not isinstance(z, (str, RemoteColumn)):
        raise TypeError("For a remote design, `z` must be a column of the table, a SQL expression (a string) or a "
                        "column of the design.")
    with D._using(z, w):
        return _remote_moments(D, z, w, centered)


def _remote_moments(D: Any, z: Any, w: Any, centered: bool) -> dict[str, Any]:
    from . import _core
    from ._remote import _sql_double

    mo = D._moments([z], w, True, sum_y=centered)
    out = {"xtx": mo["xtx"], "xty": mo["xty"][:, 0], "yty": float(mo["yty"][0, 0]), "n": mo["n"],
           "sumw": mo["sumw"]}
    if not centered:
        return out
    out["sumy"] = mo["sumy"]
    zbar = mo["sumy"] / mo["sumw"]
    if not np.isfinite(zbar) or out["yty"] != out["yty"]:
        # (a missing response or weight: every sum of z is missing, as in R; the database skips NULLs)
        out["tss"] = float("nan")
        return out
    ze = D._expr(z, "z")
    wsql = None if w is None else D._expr(w, "w")
    # (the rows and the missing values are those of the moments: the same base statement)
    dev = "((%s) - %s)" % (ze, _sql_double(zbar))
    desc = D._desc_for(dev + " " + str(wsql))
    base = _core.sql_request(D._kw, desc, "moments", ([dev], wsql, None, False, False, None))[0]
    if w is None:
        term = "__xtx_y1 * __xtx_y1"
    else:
        # as the core's second pass: a finite deviation of zero weight adds nothing (d^2 may overflow, and
        # 0 * Inf is NaN); (w d) d where d^2 overflows or underflows
        d, wd = "__xtx_y1", "CAST(__xtx_w AS DOUBLE)"
        term = (f"CASE WHEN {wd} = 0 AND isfinite({d}) THEN CAST(0 AS DOUBLE) "
                f"WHEN isfinite({d}) AND {d} <> 0 AND (isinf({d} * {d}) OR {d} * {d} < {_sql_double(np.finfo(float).tiny)}) "
                f"THEN ({wd} * {d}) * {d} ELSE ({d} * {d}) * {wd} END")
    df = D._query(f"WITH b AS ({base}) SELECT SUM({term}) AS t FROM b")
    out["tss"] = float(df["t"].iloc[0])
    return out
