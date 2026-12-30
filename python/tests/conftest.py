"""The remote designs of the tests keep the statements that they send (D._log). A server that the environment names must
be tested: when a driver is missing, its tests fail, and are not skipped."""

import importlib
import os

import pytest

from XtX import _remote

_remote._LOG_SQL = True

DRIVERS = {"duckdb", "psycopg", "sqlalchemy", "trino", "pyspark"}
if any(f"XTX_TEST_{db}" in os.environ for db in ("POSTGRES", "MYSQL", "MARIADB", "TRINO", "SPARK")):
    _importorskip = pytest.importorskip

    def importorskip(modname, *args, **kwargs):
        if modname.split(".")[0] in DRIVERS:
            importlib.import_module(modname)
        return _importorskip(modname, *args, **kwargs)

    pytest.importorskip = importorskip
