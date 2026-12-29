"""Sources of remote designs beyond a table: Parquet paths and DuckDB relations.

Kata e711.
"""

from __future__ import annotations

import os
from typing import Any

from ._remote_dialects import DialectConnection, is_database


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


def _parquet_select(paths: Any) -> str:
    ps = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ps = [os.fspath(p) for p in ps]
    for p in ps:
        if "\0" in p:
            raise ValueError("A Parquet path has an embedded null character.")
    return "SELECT * FROM read_parquet([%s])" % ", ".join(_quote_string(p) for p in ps)


def parquet_design(spec: Any, paths: Any, *, table: str | None = None, **kw: Any):
    """remote_design() on Parquet files.

    Like R, a private in-memory DuckDB connection reads the files with
    ``read_parquet([...])`` (the statement ``SELECT * FROM read_parquet([...])``);
    the design owns it, and it is closed when the design is garbage collected.
    """
    from ._remote import remote_design

    if table is not None:
        raise ValueError("Give `table` only with a connection.")
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover
        raise ImportError("remote designs need duckdb: pip install XtX[remote]") from e
    select = _parquet_select(paths)
    con = duckdb.connect()
    try:
        return remote_design(spec, con, _select=select, **kw)
    except BaseException:
        con.close()
        raise


def is_relation(x: Any) -> bool:
    """Is `x` a DuckDB relation, such as ``con.table("d")`` (without importing duckdb)?"""
    return type(x).__name__ == "DuckDBPyRelation" and hasattr(x, "query")


class RelationConnection:
    """The part of a connection that a remote design uses, for the connection of a relation, which duckdb does not
    give: each statement reads the relation by the name NAME, that duckdb defines for that statement alone."""

    NAME = "xtx_relation"

    def __init__(self, relation: Any):
        self._relation = relation

    def types(self) -> dict[str, str]:
        return dict(zip(self._relation.columns, map(str, self._relation.types)))

    def execute(self, sql: str) -> Any:
        return self._relation.query(self.NAME, sql)

    def write(self, name: str, frame: Any) -> None:
        """A data frame as the temporary table `name`: a relation registers no frame, and duckdb reads the local
        variable that the statement names (not mangled: one underscore)."""
        _xtx_values = frame  # noqa: F841
        self._relation.query(self.NAME, f'CREATE TEMPORARY TABLE "{name}" AS SELECT * FROM _xtx_values')


def relation_design(spec: Any, relation: Any, *, table: str | None = None, **kw: Any):
    """remote_design() on the rows of a DuckDB relation."""
    from ._remote import remote_design

    if table is not None:
        raise ValueError("Give `table` only with a connection.")
    return remote_design(spec, RelationConnection(relation), _select=f"SELECT * FROM {RelationConnection.NAME}", **kw)


def database_design(spec: Any, con: Any, *, table: str | None = None, dialect: str | None = None, **kw: Any):
    """remote_design() on a table of another database (see _remote_dialects.py)."""
    from ._remote import remote_design

    return remote_design(spec, DialectConnection(con, dialect), table, **kw)


def column_names(data: Any, table: str | None) -> list[str]:
    """The names of the columns of a source of remote designs."""
    if is_relation(data):
        return list(data.columns)
    if is_parquet_source(data):
        import duckdb

        with duckdb.connect() as con:
            return list(con.sql(_parquet_select(data)).columns)
    if table is None:
        return []  # (an error of remote_design())
    if is_database(data):
        return list(DialectConnection(data).types(table))
    return list(data.table('"%s"' % table.replace('"', '""')).columns)
