"""Sources of remote designs beyond a table: Parquet paths.

Kata e711.
"""

from __future__ import annotations

import os
from typing import Any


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


def parquet_design(formula: Any, paths: Any, *, table: str | None = None, make: Any = None, **kw: Any):
    """A remote design on Parquet files: see :func:`XtX.design_matrix`.

    Like R, a private in-memory DuckDB connection reads the files with
    ``read_parquet([...])`` (the statement ``SELECT * FROM read_parquet([...])``);
    the design owns it, and it is closed when the design is garbage collected.
    `make`: what builds the design on the connection (remote_design(), or that of design_matrices()).
    """
    from ._remote import remote_design

    if table is not None:
        raise ValueError("Give `table` only with a connection.")
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover
        raise ImportError("remote designs need duckdb: pip install XtX[remote]") from e
    ps = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ps = [os.fspath(p) for p in ps]
    for p in ps:
        if "\0" in p:
            raise ValueError("A Parquet path has an embedded null character.")
    con = duckdb.connect()
    try:
        select = "SELECT * FROM read_parquet([%s])" % ", ".join(_quote_string(p) for p in ps)
        return (make or remote_design)(formula, con, _select=select, **kw)
    except BaseException:
        con.close()
        raise
