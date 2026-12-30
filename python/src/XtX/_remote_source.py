"""Sources of remote designs beyond a table: Parquet paths and DuckDB relations.

Kata e711.
"""

from __future__ import annotations

import contextlib
import glob
import itertools
import os
import re
import threading
import uuid
import weakref
from collections import deque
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


def _full_path(p: str) -> str:
    """A path that keeps its meaning after os.chdir(), as DuckDB reads it: it takes [, * and ? for a pattern, also in
    the name of a file that exists."""
    if os.path.exists(p):
        return glob.escape(os.path.abspath(p))
    full = re.match(r"[A-Za-z][A-Za-z0-9+.-]*:|[/\\~]", p)  # (a URL, a drive, the root or the home)
    return p if full else os.path.join(glob.escape(os.getcwd()), p)


def _parquet_select(paths: Any) -> str:
    ps = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ps = [os.fspath(p) for p in ps]
    for p in ps:
        if "\0" in p:
            raise ValueError("A Parquet path has an embedded null character.")
    return _core.sql_text("parquet", [_full_path(p) for p in ps])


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
    """The part of a connection that a remote design uses, for the connection of a relation: each statement reads the
    relation by a name that duckdb defines for that statement alone. For that time it is a view of the connection, which
    a statement of another thread can see too: each object has its own name, so that none reads another relation."""

    _numbers = itertools.count(1)

    def __init__(self, relation: Any):
        self._relation, self.name = relation, f"xtx_relation_{next(self._numbers)}"
        # (The object that the user has, or None: duckdb does not document it. Then two relations of one connection do
        # not take turns, and duckdb refuses the second statement.)
        self.connection = getattr(relation, "_con", None)

    def sql(self) -> str:
        return self._relation.sql_query()

    def table(self) -> list[str]:
        """The parts of the name when the relation is a table or a view, such as con.table("s.d"), and not a query."""
        name = self.sql().removeprefix(_core.sql_text("fn", "table", [""]))
        if not re.fullmatch(r'(?:"(?:[^"]|"")+"(?:\.|$)){1,3}', name):
            return []
        return [p.replace('""', '"') for p in re.findall(r'"((?:[^"]|"")+)"', name)]

    def types(self) -> dict[str, str]:
        return dict(zip(self._relation.columns, map(str, self._relation.types)))

    def execute(self, sql: str) -> Any:
        return self._relation.query(self.name, sql)

    def write(self, name: str, frame: Any) -> None:
        """Copy a data frame to the temporary table `name`. A relation has no register(): duckdb finds a frame by the
        name of a Python variable, but reads a table of that name first. So the variable has a random name."""
        variable = f"{name}_{uuid.uuid4().hex}"
        eval("query(name, sql)", {variable: frame, "query": self._relation.query, "name": self.name,
                                  "sql": _core.sql_text("copy", name, variable)})


def _connection(con: Any) -> Any:
    """The connection of the user under `con`: the same object for its tables, its relations and all its designs."""
    if isinstance(con, DialectConnection):
        return con.con
    return con.connection if isinstance(con, RelationConnection) and con.connection is not None else con


# (by the id of a connection, since those of sqlite3 take no weak reference: a lock lives while a statement has it)
_locks: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_locks_guard = threading.Lock()


def in_turn(con: Any) -> Any:
    """The lock of a connection, from a statement to its rows: DuckDB refuses two statements at a time, and keeps the
    result of execute() on the connection, where a thread could read the rows of another thread's statement. Several
    drivers of other databases mix them too. An engine lends each statement a connection of its own."""
    if isinstance(con, DialectConnection) and con.parallel:
        return contextlib.nullcontext()
    with _locks_guard:
        return _locks.setdefault(id(_connection(con)), threading.RLock())


# The temporary tables that nothing refers to, with weak references to their connections.
_unused: deque = deque()


def _drop_later(owner: Any, con: Any, name: str) -> None:
    """Drop temporary table `name` once `owner` is gone.  That can be at any time, also while a result is read from the
    connection: the table is only listed here, and the next statement of XtX on the connection drops it."""
    weakref.finalize(owner, _unused.append, (weakref.ref(_connection(con)), name)).atexit = False


def _drop_unused(con: Any) -> None:
    for _ in range(len(_unused)):
        try:
            where, name = _unused.popleft()
        except IndexError:  # (another thread)
            return
        if where() is _connection(con):
            with contextlib.suppress(Exception):
                con.execute(_core.sql_text("drop_table", name))
        elif where() is not None:
            _unused.append((where, name))


def source_of_views(con: Any, select: str, table: str | None, text: str) -> str:
    """The statement of the rows of a view or a query, which each product reads again. Refuses a source that gives other
    rows each time: a sample, or a random function, in its `text` or in that of a view that it reads. X'X and X'y would
    come from different rows. And DuckDB looks up the names in these texts again: the statement stops when a temporary
    table made later hides one of the tables."""
    with in_turn(con):
        read = con.execute(_core.sql_text("definitions", text)).fetchall()
    if _core.sql_volatile(text, [r[:2] for r in read]):
        raise ValueError(
            f"{'The relation' if table is None else table} gives other rows or values each time it is read (a sample, or "
            "a random function), and each product of a remote design reads it again. Store its rows in a table first.")
    return _core.sql_text("source", select, text, *([r[j] for r in read] for j in range(3)),
                          read[0][3] if read else None)


def relation_design(spec: Any, relation: Any, *, table: str | None = None, **kw: Any):
    """remote_design() on the rows of a DuckDB relation."""
    from ._remote import remote_design

    if table is not None:
        raise ValueError("Give `table` only with a connection.")
    con = RelationConnection(relation)
    return remote_design(spec, con, _select=_core.sql_text("fn", "table", [con.name]), **kw)


def database_design(spec: Any, con: Any, *, table: str | None = None, dialect: str | None = None, **kw: Any):
    """remote_design() on a table of a database other than DuckDB."""
    from ._remote import remote_design

    return remote_design(spec, DialectConnection(con, dialect), table, **kw)


def find_table(run: Any, name: list[str]) -> list[Any]:
    """The rows of DuckDB's catalog that a name stands for. A name with dots that is no table, as ``"s.d"``, is table
    ``d`` of schema ``s``, as in the other databases."""
    found = run(_core.sql_text("catalog", name)) if name else []
    if not found and len(name) == 1 and name[0].count(".") in (1, 2):
        found = run(_core.sql_text("catalog", name[0].split(".")))
    return found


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
        return list(DialectConnection(data, dialect).source(table)[1])
    found = find_table(lambda q: data.execute(q).fetchall(), [table])
    return list(data.table(".".join(_core.sql_quote(found[0][:-1] if len(found) == 1 else [table]))).columns)
