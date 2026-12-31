"""Grouped centering uses the same joined means for all group sizes."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest

import XtX


def test_missing_products():
    model_matrix = pytest.importorskip("formulaic").model_matrix
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(g INTEGER, x REAL, y REAL)")
        con.execute("INSERT INTO d VALUES (1, 1, 3), (1, 3, NULL)")
        d = model_matrix("~0+x", con, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "d"})
        g = XtX.design_groups(d, "g")
        values = XtX.column_stack([d, d.column("y")])
        assert g.G == 1
        with XtX.design_fuse() as out:
            z = values - g @ XtX.design_statistic(values, "mean", by=g)
            out.output(gram=z.T @ z)
        np.testing.assert_array_equal(out["gram"], [[2, np.nan], [np.nan, np.nan]])


def test_sqlite_known_groups_one_statement():
    model_matrix = pytest.importorskip("formulaic").model_matrix
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(g INTEGER, x REAL, y REAL)")
        con.executemany("INSERT INTO d VALUES (?, ?, ?)",
                        ((i % 50000, i // 50000, 2 * (i // 50000)) for i in range(100000)))
        d = model_matrix("~0+x+y", con, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "d"})
        g = XtX.design_groups(d, "g")
        assert g.G == 50000
        start = len(d._log)
        with XtX.design_fuse() as out:
            z = d - g @ XtX.design_statistic(d, "mean", by=g)
            out.output(gram=z.T @ z)
        assert len(d._log) == start + 1 and "JOIN" in d._log[-1]
        np.testing.assert_array_equal(out["gram"], [[25000, 50000], [50000, 100000]])
