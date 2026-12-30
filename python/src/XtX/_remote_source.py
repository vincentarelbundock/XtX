"""Sources of remote designs beyond a table: Parquet paths and DuckDB relations.

Kata e711.
"""

from __future__ import annotations

import contextlib
import os
import uuid
import weakref
from collections import deque
from functools import cached_property
from typing import Any

from . import _core
from ._remote_dialects import DialectConnection, is_database


def is_parquet_source(data: Any) -> bool:
    """Is `data` Parquet paths: a path (a string or ``os.PathLike``, globs allowed) or a non-empty list or
    tuple of them?"""
    def one(x: Any) -> bool:
        return isinstance(x, (str, os.PathLike))

    if isinstance(data, (list, tuple)):
        return len(data) > 0 and all(one(x) for x in data)
    return one(data)


def _parquet_select(paths: Any) -> str:
    ps = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ps = [os.fspath(p) for p in ps]
    for p in ps:
        if "\0" in p:
            raise ValueError("A Parquet path has an embedded null character.")
    return _core.sql_text("parquet", ps)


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

    @cached_property
    def id(self) -> int:
        """The number of the connection, which other relations of it have too."""
        return self.execute(_core.sql_text("fn", "connection", [])).fetchall()[0][0]

    def write(self, name: str, frame: Any) -> None:
        """Copy a data frame to the temporary table `name`. A relation has no register(): duckdb finds a frame by the
        name of a Python variable, but reads a table of that name first. So the variable has a random name."""
        variable = f"{name}_{uuid.uuid4().hex}"
        eval("query(NAME, sql)", {variable: frame, "query": self._relation.query, "NAME": self.NAME,
                                  "sql": _core.sql_text("copy", name, variable)})


# The temporary tables that nothing refers to, with their connections: a weak reference, or the number of that of a relation.
_unused: deque = deque()


def _drop_later(owner: Any, con: Any, name: str) -> None:
    """Drop temporary table `name` once `owner` is gone.  That can be at any time, also while a result is read from the
    connection: the table is only listed here, and the next statement of XtX on the connection drops it."""
    where = con.id if isinstance(con, RelationConnection) else weakref.ref(con)
    weakref.finalize(owner, _unused.append, (where, name)).atexit = False


def _drop_unused(con: Any) -> None:
    for _ in range(len(_unused)):
        try:
            where, name = _unused.popleft()
        except IndexError:  # (another thread)
            return
        if isinstance(where, int):
            here, alive = isinstance(con, RelationConnection) and con.id == where, True
        else:
            here, alive = where() is con, where() is not None
        if here:
            with contextlib.suppress(Exception):
                con.execute(_core.sql_text("drop_table", name))
        elif alive:
            _unused.append((where, name))


def check_stable(con: Any, select: str, table: str | None) -> None:
    """Refuse a source that each query draws again: a sample, or a random function, in its text or in that of a view
    that it reads. Each product reads the source, and X'X and X'y would come from different rows."""
    text = con._relation.sql_query() if isinstance(con, RelationConnection) else select
    if _core.sql_volatile(text, con.execute(_core.sql_text("definitions")).fetchall()):
        raise ValueError(
            f"{'The relation' if table is None else table} gives other rows or values each time it is read (a sample, or "
            "a random function), and each product of a remote design reads it again. Store its rows in a table first.")


def relation_design(spec: Any, relation: Any, *, table: str | None = None, **kw: Any):
    """remote_design() on the rows of a DuckDB relation."""
    from ._remote import remote_design

    if table is not None:
        raise ValueError("Give `table` only with a connection.")
    return remote_design(spec, RelationConnection(relation), _select=_core.sql_text("fn", "table", [RelationConnection.NAME]),
                         **kw)


def database_design(spec: Any, con: Any, *, table: str | None = None, dialect: str | None = None, **kw: Any):
    """remote_design() on a table of a database other than DuckDB. The connection that an engine gives belongs to the
    design: the engine has it back when the design, its columns and its groupings are gone."""
    from ._remote import remote_design

    own = DialectConnection(con, dialect)
    try:
        return remote_design(spec, own, table, **kw)
    except BaseException:
        own.close()
        raise


def column_names(data: Any, table: str | None, dialect: str | None = None) -> list[str]:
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
        con = DialectConnection(data, dialect)
        try:
            return list(con.source(table)[1])
        finally:
            con.close()
    return list(data.table('"%s"' % table.replace('"', '""')).columns)
