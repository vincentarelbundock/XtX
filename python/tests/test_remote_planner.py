"""Bounds and arithmetic invariants of the shared SQL generator."""

from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core
from _frames import design_matrix


def test_generated_scans_check_the_base_for_volatility():
    base = "SELECT %s AS x FROM (SELECT * FROM d) AS s WHERE TRUE"
    assert not _core.sql_volatile(base % "s.x", [])
    assert _core.sql_volatile(base % "random()", [])


def test_wide_gram_keeps_sqlite_projections_bounded():
    names = [f"x{i}" for i in range(62)]
    x = np.arange(3 * len(names), dtype=float).reshape(3, -1)
    with closing(sqlite3.connect(":memory:")) as con:
        pd.DataFrame(x, columns=names).to_sql("wide", con, index=False)
        d = design_matrix("~ " + " + ".join(names), con, table="wide")
        X = np.column_stack([np.ones(len(x)), x])
        ref = X.T @ X
        np.testing.assert_array_equal(d.crossprod(), ref)
        # Split the wide projection before it reaches SQLite.
        sql = [q for q in d._log if q.startswith("WITH b AS")]
        assert len(sql) == 2
        out = XtX.design_fuse(gram=lambda: d.crossprod(), total=lambda: d.sum())
        np.testing.assert_array_equal(out["gram"], ref)
        np.testing.assert_array_equal(out["total"], X.sum(axis=0))


@pytest.mark.parametrize("exponent", [600, -600])
def test_interaction_gram_respects_term_boundaries(exponent):
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute(f"CREATE TABLE d AS SELECT pow(2,{exponent}) AS x, pow(2,{-exponent}) AS z, 1 AS w")
        d = design_matrix("~ 0 + x:z", con, table="d")
        np.testing.assert_array_equal(d.crossprod(), [[1.]])
        out = XtX.design_fuse(gram=lambda: d.crossprod(), weighted=lambda: d.crossprod(weights="w"))
        for result in out.values():
            np.testing.assert_array_equal(result, [[1.]])


def test_dense_enum_offsets_are_wide_enough():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        for n in (16, 17):
            con.execute(f"CREATE TYPE lev{n} AS ENUM (" + ",".join(f"'{i}'" for i in range(n)) + ")")
            con.execute(f"CREATE OR REPLACE TABLE d AS SELECT i::varchar::lev{n} AS f, "
                        f"i::varchar::lev{n} AS h FROM range({n}) t(i)")
            d = design_matrix("~ 0 + f:h", con, table="d")
            y = np.asarray(d @ np.arange(1., n*n + 1))
            np.testing.assert_array_equal(np.sort(y.ravel()), 1 + (n + 1) * np.arange(n))


def test_volatile_inputs_are_not_replayed_on_a_split():
    names = [f"x{i}" for i in range(62)]
    with closing(sqlite3.connect(":memory:")) as con:
        pd.DataFrame(np.ones((2, len(names))), columns=names).to_sql("wide", con, index=False)
        D = design_matrix("~ " + " + ".join(names), con, table="wide")
        with pytest.raises(ValueError, match="several scans"):
            D.crossprod(weights="random()")
