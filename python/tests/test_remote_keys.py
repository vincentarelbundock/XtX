"""Database text comparison and driver conversion must preserve distinct group keys."""

import sqlite3
from contextlib import closing
from decimal import Decimal

import numpy as np
import pytest
from formulaic import model_matrix

import XtX


def _design(con):
    return model_matrix("~ 0 + f", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})


@pytest.mark.parametrize("backend, collation", [("sqlite", "NOCASE"), ("sqlite", "RTRIM"), ("duckdb", "NOCASE")])
def test_text_keys_compare_by_value(backend, collation):
    db = sqlite3 if backend == "sqlite" else pytest.importorskip("duckdb")
    with closing(db.connect(":memory:")) as con:
        con.execute(f"CREATE TABLE d(f VARCHAR COLLATE {collation}, x INTEGER)")
        con.executemany("INSERT INTO d VALUES (?, ?)", list(zip(["A", "a", "b", "a", "b ", "á"], range(1, 7))))
        d = _design(con)
        counts = [1, 2, 1, 1, 1]
        np.testing.assert_array_equal(d.crossprod(), np.diag(counts))
        np.testing.assert_array_equal(XtX.design_statistic(d, "sum", by="f").values, np.diag(counts))
        groups = XtX.design_groups(d, "f")
        np.testing.assert_array_equal(groups.counts, counts)
        np.testing.assert_array_equal(groups.T @ "x", [1, 6, 3, 5, 6])
        # Dummies, paired contrasts and the joined prediction.
        np.testing.assert_array_equal((d @ np.eye(5)[0]).sum(), 1)
        np.testing.assert_array_equal((d @ np.array([1, -1, 0, 0, 0])).sum(), -1)
        np.testing.assert_array_equal((d @ np.array([1, -1, 0, 0, 4])).sum(), 3)
        np.testing.assert_array_equal((d @ np.arange(5)).sum(), 11)
        result = dict(gram=d.crossprod(), rhs=d.T @ "x")
        np.testing.assert_array_equal(result["gram"], np.diag(counts))
        np.testing.assert_array_equal(result["rhs"], [1, 6, 3, 5, 6])
        if backend == "duckdb":
            compound = XtX.design_statistic(d, "sum", by="s.f || ''")
            np.testing.assert_array_equal(compound.values, np.diag(counts))
            cells = XtX.design_cells(d, y=d.column("x"))
            X = cells["X"]
            np.testing.assert_array_equal(X.T @ (cells["n"][:, None] * X), np.diag(counts))
            np.testing.assert_array_equal(X.T @ cells["totals"]["y"], [1, 6, 3, 5, 6])


def test_driver_decimal_keys():
    # Emulate a DB-API driver returning exact NUMERICs, with SQLite doing the grouping.
    def decimals(cursor, row):
        return tuple(Decimal(v) if name == "__xtx_g" else v for (name, *_), v in zip(cursor.description, row))

    with closing(sqlite3.connect(":memory:")) as con:
        con.row_factory = decimals
        con.execute("CREATE TABLE d(f INTEGER, k NUMERIC(20,0))")
        con.executemany("INSERT INTO d VALUES (?, ?)", [(1, 2**53), (2, 2**53 + 1), (3, 2**53 + 1)])
        d = _design(con)
        groups = XtX.design_groups(d, "k")
        assert groups.levels["k"].tolist() == [2**53, 2**53 + 1]
        np.testing.assert_array_equal(groups.counts, [1, 2])
        np.testing.assert_array_equal(groups.T @ "f", [1, 5])
        np.testing.assert_array_equal((groups @ np.array([1.0, 2.0])).sum(), 5)


def test_small_decimal_lookup_matches_database_spelling():
    # str(Decimal) can use an exponent while CAST(... AS VARCHAR) retains the scale.
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(f INTEGER, k DECIMAL(38,20))")
        con.execute("INSERT INTO d VALUES (1, 0.00000001), (2, 0.00000002), (3, 0.00000001)")
        groups = XtX.design_groups(_design(con), "k")
        np.testing.assert_array_equal((groups @ np.array([1.0, 2.0])).sum(), 4)
