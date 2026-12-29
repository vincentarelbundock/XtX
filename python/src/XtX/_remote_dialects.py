"""Remote designs on databases other than DuckDB.

XtX writes every statement in DuckDB's SQL.  A :class:`DialectConnection` stands for the connection of another
database: it translates each statement (``core/dialect.c``), runs it with the driver of the user, and gives the rows
as DuckDB's Python driver does.  No driver is imported here: a connection is recognised by the module of its class.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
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


def is_database(x: Any) -> bool:
    """Is `x` a connection to a database other than DuckDB that remote designs know?"""
    return _driver(x) is not None


class _Result:
    """The rows of a statement, with the methods of DuckDB's results that remote designs use."""

    def __init__(self, names: list[str], rows: Iterator[Any]):
        self._names, self._rows = names, rows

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

    def fetch_df_chunk(self, vectors: int = 1) -> pd.DataFrame:
        return self._frame([tuple(r) for r in itertools.islice(self._rows, vectors * 2048)])


def _column(values: tuple) -> Any:
    """A column of a result: float64 for numbers with a NULL (NaN) or decimals, else what pandas makes of it."""
    kinds = {type(v) for v in values}
    if kinds and kinds <= {int, float, Decimal, type(None)} and kinds != {int} and kinds != {type(None)}:
        return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
    return pd.Series(list(values), dtype=object if str in kinds else None)


def _type(name: str) -> str:
    """The DuckDB type (its family) of a column with the type `name` in another database."""
    t = name.strip().lower()
    base = t.split("(")[0].strip()
    if base in ("bool", "boolean", "bit"):
        return "BOOLEAN"
    if base in ("date",):
        return "DATE"
    if base.startswith(("timestamp", "datetime", "smalldatetime")):
        return "TIMESTAMP"
    if base.startswith("interval") or base in ("point", "year"):
        return base.upper()
    if base.startswith(("float", "double", "real", "numeric", "decimal", "number", "bignumeric", "money",
                        "smallmoney")):
        return "DOUBLE"
    if base in ("bigint", "int8", "int64", "long"):
        return "BIGINT"
    if "int" in base or base in ("short", "byte", "smallserial", "serial", "bigserial"):
        return "INTEGER"
    if any(w in base for w in ("char", "text", "string", "clob", "uuid", "uniqueidentifier", "enum", "bpchar")):
        return "VARCHAR"
    return name.upper()


def _text(s: str) -> str:
    return "'%s'" % s.replace("'", "''")


class DialectConnection:
    """A connection to a database, for the statements of remote designs.  ``dialect``: the name of its SQL."""

    def __init__(self, con: Any, dialect: str | None = None):
        self._con, self._kind = con, _driver(con) or "dbapi"
        self._names: list[str] = []  # the Boolean and text columns, and "b" or "t" for each
        self._kinds = ""
        if self._kind == "alchemy" and not hasattr(con, "exec_driver_sql"):  # an engine
            self._con = con.connect()
        self.dialect = dialect or self._find()

    def _find(self) -> str:
        con = self._con
        name: str | None
        if self._kind in ("spark", "bigquery"):
            return self._kind
        if self._kind == "alchemy":
            name = _ALCHEMY.get(con.dialect.name)
            if name is None:
                raise ValueError(f"Remote designs do not know the SQL of {con.dialect.name}.")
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
        return id(self._con), self.dialect, tuple(self._names), self._kinds

    def _run(self, sql: str) -> _Result:
        """The rows of a statement in the SQL of the database."""
        if self._kind == "spark":
            data = self._con.sql(sql)
            return _Result(list(data.columns), iter(data.collect()))
        if self._kind == "bigquery":
            result = self._con.query(sql).result()
            return _Result([f.name for f in result.schema], (r.values() for r in result))
        if self._kind == "alchemy":
            result = self._con.exec_driver_sql(sql)
            return _Result(list(result.keys()), iter(result))
        cursor = self._con.cursor()
        cursor.execute(sql)
        names = [d[0].decode() if isinstance(d[0], bytes) else d[0] for d in cursor.description]

        def rows() -> Iterator[Any]:
            while chunk := cursor.fetchmany(_CHUNK):
                yield from chunk
            cursor.close()

        return _Result(names, rows())

    def translate(self, sql: str) -> str:
        return _core.sql_translate(self.dialect, sql, self._names, self._kinds)

    def execute(self, sql: str) -> _Result:
        return self._run(self.translate(sql))

    def types(self, table: str) -> dict[str, str]:
        """The columns of a table or view (``"table"``, ``"schema.table"``), with their types in DuckDB's names."""
        out = {c: _type(t) for c, t in self._columns(table)}
        if not out:
            raise ValueError(f"The database has no table or view `{table}`.")
        kinds = {"BOOLEAN": "b", "VARCHAR": "t"}
        self._names = [c for c, t in out.items() if t in kinds]
        self._kinds = "".join(kinds[out[c]] for c in self._names)
        return out

    def _columns(self, table: str) -> list[tuple[str, str]]:
        quoted = self.translate('SELECT * FROM "%s"' % table.replace('"', '""'))[len("SELECT * FROM "):]
        if self.dialect == "postgres":  # (temporary tables and the search path too)
            sql = ("SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = "
                   f"CAST({_text(quoted)} AS regclass) AND attnum > 0 AND NOT attisdropped ORDER BY attnum")
        elif self.dialect == "sqlite":
            schema, _, name = table.rpartition(".")
            rows = self._run(f"SELECT name, type FROM pragma_table_info({_text(name)}"
                             + (f", {_text(schema)}" if schema else "") + ")").fetchall()
            return [(c, t or self._sqlite_type(c, quoted)) for c, t in rows]
        elif self.dialect in ("mysql", "mariadb"):
            sql = f"SHOW COLUMNS FROM {quoted}"
        elif self.dialect == "spark":
            sql = f"DESCRIBE TABLE {quoted}"
        elif self.dialect == "trino":
            sql = f"DESCRIBE {quoted}"
        elif self.dialect == "sqlserver":
            sql = ("SELECT c.name, t.name FROM sys.columns c JOIN sys.types t ON c.user_type_id = t.user_type_id "
                   f"WHERE c.object_id = OBJECT_ID({_text(quoted)}) ORDER BY c.column_id")
        else:
            schema, _, name = table.rpartition(".")
            sql = (f"SELECT column_name, data_type FROM `{schema}`.INFORMATION_SCHEMA.COLUMNS "
                   f"WHERE table_name = {_text(name)} ORDER BY ordinal_position")
        out = []
        for row in self._run(sql).fetchall():
            name, ty = (x.decode() if isinstance(x, bytes) else x for x in row[:2])
            if not name or name.startswith("#"):  # Spark: the partitions of the table follow
                break
            out.append((name, ty))
        return out

    def _sqlite_type(self, column: str, table: str) -> str:
        """The type of a column without one (an expression of a view): that of its first value."""
        q = '"%s"' % column.replace('"', '""')
        rows = self._run(f"SELECT typeof({q}) FROM {table} WHERE {q} IS NOT NULL LIMIT 1").fetchall()
        return rows[0][0] if rows else "real"
