"""Partitioned centering uses only counts already known to the graph."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest

import XtX
from XtX import _core


def test_window_choice_and_missing_products():
    rows = "SELECT 1 AS g, 1.0 AS x1, 3.0 AS x2 UNION ALL SELECT 1, 3.0, NULL"
    for engine in ("sqlite", "postgres"):
        assert not _core.sql_within(engine, 50000, 2, rows, 0)
        assert not _core.sql_within(engine, 50000, 2, rows, 1000000)
        assert not _core.sql_within(engine, 50000, 3, rows, 100000)
        assert "PARTITION BY" in _core.sql_within(engine, 50000, 2, rows, 100000)
    assert not _core.sql_within("sqlite", 50000, 2, rows, 50000)
    with closing(sqlite3.connect(":memory:")) as con:
        sql = _core.sql_within("sqlite", 50000, 2, rows, 100000)
        assert con.execute(sql).fetchone() == (2, None, None, 1, 2)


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
        assert len(d._log) == start + 1 and "PARTITION BY" in d._log[-1]
        np.testing.assert_array_equal(out["gram"], [[25000, 50000], [50000, 100000]])
