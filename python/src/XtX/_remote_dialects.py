"""Remote designs on databases other than DuckDB.

XtX writes every statement in DuckDB's SQL.  A :class:`DialectConnection` stands for the connection of another
database: it translates each statement (``core/dialect.c``), runs it with the driver of the user, and gives the rows
as DuckDB's Python driver does.  No driver is imported here: a connection is recognised by the module of its class.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from typing import Any

import numpy as np

from . import _core
from ._optional import pd

# The database of a DB-API connection, by the first part of the name of its module (None: ask the connection)
_MODULES = {
    "sqlite3": "sqlite", "psycopg": "postgres", "psycopg2": "postgres", "pg8000": "postgres",
    "redshift_connector": "postgres", "pymysql": None, "MySQLdb": None, "mysql": None, "mariadb": None,
    "pyodbc": None, "pymssql": "sqlserver", "trino": "trino", "pyathena": "trino", "databricks": "spark",
}
# SQLAlchemy's names
_ALCHEMY = {
    "postgresql": "postgres", "redshift": "postgres", "sqlite": "sqlite", "mysql": "mysql", "mariadb": "mariadb",
    "mssql": "sqlserver", "databricks": "spark", "trino": "trino", "awsathena": "trino", "bigquery": "bigquery",
}
_DBMS = (("sql server", "sqlserver"), ("postgres", "postgres"), ("redshift", "postgres"), ("sqlite", "sqlite"),
         ("mariadb", "mariadb"), ("mysql", "mysql"), ("spark", "spark"), ("databricks", "spark"),
         ("athena", "trino"), ("trino", "trino"), ("presto", "trino"))

_CHUNK = 65536


def _driver(con: Any) -> str | None:
    """How to use a connection: "dbapi", "alchemy", "spark", "bigquery"; None if it is not one."""
    for cls in type(con).__mro__:
        module, name = cls.__module__ or "", cls.__name__
        top = module.split(".")[0]
        if top == "sqlalchemy" and name in ("Engine", "Connection"):
            return "alchemy"
        if top == "pyspark" and name == "SparkSession":
            return "spark"
        if module.startswith("google.cloud.bigquery"):
            return "bigquery" if name == "Client" else "dbapi" if name == "Connection" else None
        if top in _MODULES and callable(getattr(con, "cursor", None)):
            return "dbapi"
    return None


def dialect_of(con: Any) -> str:
    """The name of the SQL that the connection of a design reads."""
    return getattr(con, "dialect", "duckdb")


def is_database(x: Any) -> bool:
    """Is `x` a connection to a database other than DuckDB that remote designs know?"""
    return _driver(x) is not None


def driver_error(e: BaseException) -> BaseException:
    """The error of the driver: that of SQLAlchemy has the text of the statement, with the messages that the database
    would give for other reasons."""
    return getattr(e, "orig", None) or e


@contextmanager
def _numeric_text() -> Iterator[None]:
    """The error of SQLite for text in a numeric column (put_from() in core/dialect.c), without what its driver adds."""
    try:
        yield
    except Exception as e:
        text = re.search("Column `.*? for a missing value", str(driver_error(e)), re.DOTALL)
        if text is None:
            raise
        raise ValueError(f"{text[0]}.") from e


class _Result:
    """The rows of a statement, with the methods of DuckDB's results that remote designs use."""

    def __init__(self, names: list[str], rows: Iterator[Any]):
        self._names, self._rows = names, rows

    @_numeric_text()
    def fetchall(self) -> list[tuple]:
        return [tuple(r) for r in self._rows]

    def _frame(self, rows: list[tuple]) -> pd.DataFrame:
        columns = list(zip(*rows)) if rows else [()] * len(self._names)
        out = {i: _column(c) for i, c in enumerate(columns)}
        frame = pd.DataFrame(out, index=range(len(rows)))
        frame.columns = self._names
        return frame

    def df(self) -> pd.DataFrame:
        return self._frame(self.fetchall())

    @_numeric_text()
    def fetch_df_chunk(self, vectors: int = 1) -> pd.DataFrame:
        return self._frame([tuple(r) for r in itertools.islice(self._rows, vectors * 2048)])


def _column(values: tuple) -> Any:
    """Keep exact Decimal keys. Numeric reductions cast their own result columns to float64."""
    kinds = {type(v) for v in values}
    if kinds and kinds <= {int, float, type(None)} and kinds != {int} and kinds != {type(None)}:
        return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
    return pd.Series(list(values), dtype=object if str in kinds or Decimal in kinds else None)


def _type(name: str) -> str:
    """The DuckDB type (its family) of a column with the type `name` in another database."""
    t = name.strip().lower()
    base = t.split("(")[0].strip()
    if base in ("bool", "boolean", "bit"):
        return "BOOLEAN"
    if base in ("date",):
        return "DATE"
    if base.startswith(("timestamp", "datetime")):
        return "TIMESTAMP"
    if base.startswith("interval") or base in ("point", "year"):
        return base.upper()
    if base.startswith(("float", "double", "real", "numeric", "decimal", "number", "bignumeric", "money")):
        return "DOUBLE"
    if base in ("bigint", "int8", "int64", "long"):
        return "BIGINT"
    if "int" in base or base in ("short", "byte", "smallserial", "serial", "bigserial"):
        return "INTEGER"
    if any(w in base for w in ("char", "text", "string", "clob", "uuid", "enum", "bpchar")):
        return "VARCHAR"
    return name.upper()


def _text(s: str) -> str:
    return "'%s'" % s.replace("'", "''")


def _identifier(s: str) -> str:
    return '"%s"' % s.replace('"', '""')


class DialectConnection:
    """A connection to a database, for the statements of remote designs.  ``dialect``: the name of its SQL."""

    def __init__(self, con: Any, dialect: str | None = None):
        self.con, self._kind = con, _driver(con) or "dbapi"
        self._names: list[str] = []  # the Boolean and text columns, and "b" or "t" for each
        self._kinds = ""
        self._engine = self._kind == "alchemy" and not hasattr(con, "exec_driver_sql")
        # Does it run the statements of several threads at a time, as sessions of Spark and clients of BigQuery do? An
        # engine with a StaticPool (SQLite in memory) lends one connection to all.
        self.parallel = (self._kind in ("spark", "bigquery")
                         or self._engine and type(getattr(con, "pool", None)).__name__ != "StaticPool")
        self.dialect = dialect or self._find()
        if self.dialect == "sqlserver":
            raise ValueError("Remote designs do not support SQL Server.")

    def _find(self) -> str:
        con = self.con
        name: str | None
        if self._kind in ("spark", "bigquery"):
            return self._kind
        if self._kind == "alchemy":
            name = _ALCHEMY.get(con.dialect.name)
            if name is None:
                raise ValueError(f"Remote designs do not know the SQL of {con.dialect.name}.")
            if name == "mysql" and self._engine:
                con.connect().close()  # (an engine learns from its first connection that the server is MariaDB)
            return "mariadb" if name == "mysql" and getattr(con.dialect, "is_mariadb", False) else name
        modules = [cls.__module__ or "" for cls in type(con).__mro__]
        if modules[0].startswith("google.cloud.bigquery"):
            return "bigquery"
        name = next((_MODULES[m.split(".")[0]] for m in modules if m.split(".")[0] in _MODULES), None)
        if name is not None:
            return name
        if hasattr(con, "getinfo"):  # ODBC: SQL_DBMS_NAME
            dbms = str(con.getinfo(17)).lower()
            for word, name in _DBMS:
                if word in dbms:
                    return name
            raise ValueError(f"Remote designs do not know the SQL of {dbms}.")
        version = str(self._run("SELECT VERSION()").fetchall()[0][0]).lower()
        return "mariadb" if "mariadb" in version else "mysql"

    def same(self) -> tuple:
        """Equal for two connections whose statements can be put together (see _fuse.py)."""
        return id(self.con), self.dialect, tuple(self._names), self._kinds

    def _run(self, sql: str) -> _Result:
        """The rows of a statement in the SQL of the database."""
        rows = self._rows(sql)
        return _Result(next(rows), rows)

    def _rows(self, sql: str) -> Iterator[Any]:
        """The names of the columns of a statement, then its rows."""
        if self._kind == "spark":
            data = self.con.sql(sql)
            yield list(data.columns)
            yield from data.collect()
        elif self._kind == "bigquery":
            result = self.con.query(sql).result()
            yield [f.name for f in result.schema]
            yield from (r.values() for r in result)
        elif self._kind == "alchemy":
            # An engine lends a connection for each statement, until its rows are read or nothing refers to them.
            with self.con.connect() if self._engine else nullcontext(self.con) as con:
                if self._engine and self.dialect == "postgres":  # (no BEGIN and ROLLBACK around each statement)
                    con.execution_options(isolation_level="AUTOCOMMIT")
                # (with an empty set of parameters, the drivers of MySQL and PostgreSQL would format the `%` of the names and values)
                result = con.exec_driver_sql(sql, execution_options={"no_parameters": True})
                yield list(result.keys())
                yield from result
        else:
            cursor = self.con.cursor()
            cursor.execute(sql)
            yield [d[0].decode() if isinstance(d[0], bytes) else d[0] for d in cursor.description]
            while chunk := cursor.fetchmany(_CHUNK):
                yield from chunk
            cursor.close()

    def translate(self, sql: str) -> str:
        return _core.sql_translate(self.dialect, sql, self._names, self._kinds)

    @_numeric_text()
    def execute(self, sql: str) -> _Result:
        return self._run(self.translate(sql))

    def source(self, table: str) -> tuple[str, dict[str, str]]:
        """The rows of a table as a statement, and the type of each column."""
        if "\0" in table:
            raise ValueError("`table` has an embedded null character.")
        parts = table.split(".")
        if self.dialect == "sqlite":
            ref, columns = self._sqlite_columns(parts)
        else:
            ref, columns = self._columns(".".join(map(_identifier, parts)), parts[-1])
        out = {c: _type(t) for c, t in columns}
        if not out:
            raise ValueError(f"The database has no table or view `{table}`.")
        kinds = {"BOOLEAN": "b", "VARCHAR": "t", "DOUBLE": "n", "BIGINT": "n", "INTEGER": "n"}
        self._names = [c for c, t in out.items() if t in kinds]
        self._kinds = "".join(kinds[out[c]] for c in self._names)
        return "SELECT * FROM " + ref, out

    def _columns(self, ref: str, name: str) -> tuple[str, list[tuple[str, str]]]:
        """The table `ref` as the statements name it, and its columns."""
        quoted = self.translate("SELECT * FROM " + ref)[len("SELECT * FROM "):]
        if self.dialect == "postgres":  # (temporary tables and the search path too)
            sql = ("SELECT attname, format_type(atttypid, atttypmod), (SELECT nspname FROM pg_class JOIN pg_namespace "
                   "ON pg_namespace.oid = relnamespace WHERE pg_class.oid = attrelid) FROM pg_attribute WHERE attrelid = "
                   f"CAST({_text(quoted)} AS regclass) AND attnum > 0 AND NOT attisdropped ORDER BY attnum")
        elif self.dialect in ("mysql", "mariadb"):
            sql = f"SHOW COLUMNS FROM {quoted}"
        elif self.dialect == "spark":
            sql = f"DESCRIBE TABLE {quoted}"
        elif self.dialect == "trino":
            sql = f"DESCRIBE {quoted}"
        else:
            schema = ref[:-len(_identifier(name))]
            sql = self.translate(f"SELECT column_name, data_type FROM {schema}INFORMATION_SCHEMA.COLUMNS "
                                 f"WHERE table_name = {_text(name)} ORDER BY ordinal_position")
        out = []
        for row in self._run(sql).fetchall():
            column, ty, *schema = (x.decode() if isinstance(x, bytes) else x for x in row[:3])
            if self.dialect == "spark" and (not column or column.startswith("#")):  # the partitions of the table follow
                break
            out.append((column, ty))
        if self.dialect == "postgres" and out:  # (without its schema, a new temporary table would take its place)
            ref = f"{_identifier(schema[0])}.{_identifier(name)}"
        return ref, out

    def _sqlite_columns(self, parts: list[str]) -> tuple[str, list[tuple[str, str]]]:
        # A CTE can shadow a table even when its name is quoted. Resolve the actual schema
        # with the columns, in SQLite's search order (temp, main, then attached databases).
        if len(parts) > 2:
            raise ValueError("SQLite expects a table name or schema.table.")
        name = parts[-1]
        where = f" AND d.name = {_text(parts[0])} COLLATE NOCASE" if len(parts) == 2 else ""
        rows = self._run("SELECT d.name, p.name, p.type FROM pragma_database_list AS d "
                         f"CROSS JOIN pragma_table_xinfo({_text(name)}, d.name) AS p WHERE p.hidden <> 1{where} "
                         "ORDER BY d.seq = 1 DESC, d.seq, p.cid").fetchall()
        if not rows:
            return "", []
        schema = rows[0][0]
        ref = f"{_identifier(schema)}.{_identifier(name)}"
        return ref, [(c, t or self._sqlite_type(c, ref)) for db, c, t in rows if db == schema]

    def _sqlite_type(self, column: str, table: str) -> str:
        """The type of a column without one (an expression in a view or in CREATE TABLE AS): that of its first value."""
        rows = self._run(_core.sql_text("first_type", "SELECT * FROM " + table, column)).fetchall()
        return rows[0][0] if rows else "real"
