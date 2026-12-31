"""Sparse grouping sets in the remote Gram scan."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb

import XtX


def test_sparse_grouping_sets():
    # Unequal level counts put some shared sums outside the first branch.
    rng = np.random.default_rng(49)
    data = pd.DataFrame({f"g{j}": rng.integers(0, 9 - j, 700).astype(str) for j in range(5)})
    for j in range(10):
        data[f"x{j}"] = rng.normal(size=len(data))
    formula = "~ " + " + ".join(data.columns)
    data["w"] = rng.uniform(0.1, 3, len(data))
    data.loc[1, "x2"] = np.nan
    complete = data.dropna()
    local = design_matrix(formula, complete)
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("CREATE TABLE d AS SELECT * FROM data")
        remote = design_matrix(formula, con, table="d")
        for weighted in (False, True):
            actual = remote.T @ (remote.column("w")[:, None] * remote) if weighted else remote.crossprod()
            expected = local.T @ (complete["w"].to_numpy()[:, None] * local) if weighted else local.crossprod()
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            assert remote._log[-1].count("UNION ALL BY NAME") == 9

        # design_fuse() sends the same statements, and explain() shows them.
        # Prepare the scaled operand so all three scans are ready to preview.
        scaled = remote.column("w")[:, None] * remote
        start = len(remote._log)
        remote.crossprod(), remote.T @ scaled, remote.sum()
        apart = remote._log[start:]
        with XtX.design_fuse() as out:
            nodes = remote.crossprod(), remote.T @ scaled, remote.sum()
            out.output(**dict(zip(("gram", "weighted", "sums"), nodes)))
            shown = [s["sql"] for s in out.explain(nodes, details=True)["statements"]]
        assert sorted(remote._log[start + len(apart):]) == sorted(shown) == sorted(apart)
        np.testing.assert_allclose(out["gram"], local.crossprod(), atol=1e-10)
        np.testing.assert_allclose(out["weighted"], expected, atol=1e-10)
        np.testing.assert_allclose(out["sums"], local.sum(), atol=1e-10)

        narrow = design_matrix("~ g0 + g1 + g2 + g3 + g4 + x0", con, table="d")
        narrow.crossprod()
        assert "GROUP BY GROUPING SETS" in narrow._log[-1]


@pytest.mark.parametrize("levels, scans", [(5, 1), (70, 3)])
def test_scans_of_a_database_without_grouping_sets(levels, scans):
    # Few cells of all the factors together: one scan, whose cells XtX adds up. Many: a scan for each pair of factors.
    rng = np.random.default_rng(3)
    data = pd.DataFrame({name: rng.integers(0, levels, 900).astype(str) for name in "fgh"})
    data["x"] = rng.normal(size=len(data))
    data.loc[[2, 5], "f"] = None
    data.loc[7, "x"] = np.nan
    formula = "~ f + g + h + x"
    local = design_matrix(formula, data.dropna())
    with closing(sqlite3.connect(":memory:")) as con:
        data.to_sql("d", con, index=False)
        remote = design_matrix(formula, con, table="d")
        assert remote.shape == local.shape
        sent = []
        con.set_trace_callback(sent.append)
        gram = remote.crossprod()
        assert sum(sql.count(" FROM b") for sql in sent) == scans
        np.testing.assert_allclose(gram, local.crossprod(), atol=1e-10)
        np.testing.assert_allclose(remote.sum(), local.sum(), atol=1e-10)


@pytest.mark.parametrize("factors", [9, 11, 12])
def test_sparse_grouping_sets_at_the_limit(factors):
    rng = np.random.default_rng(47)
    data = pd.DataFrame({f"f{i}": rng.integers(0, 8, 300).astype(str) for i in range(factors)})
    for i in range(10):
        data[f"x{i}"] = rng.normal(size=len(data))
    formula = "~ " + " + ".join(data.columns)
    data["w"] = rng.uniform(.1, 3, len(data))
    local = design_matrix(formula, data)
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("CREATE TABLE d AS SELECT * FROM data")
        D = design_matrix(formula, con, table="d")
        assert D.p == local.p
        start = len(D._log)
        np.testing.assert_allclose(D.T @ (D.column("w")[:, None] * D),
                                   local.T @ (data.w.to_numpy()[:, None] * local), atol=1e-10)
        assert len(D._log) == start + 1
        assert ("UNION ALL BY NAME" in D._log[-1]) == (factors <= 11)


def test_sqlite_compound_grouping_limit():
    # Fourteen factors with pairwise interactions need 1001 sets of four.
    data = pd.DataFrame({f"f{i}": list("ab") for i in range(14)})
    formula = "~ (" + " + ".join(data.columns) + ")**2"
    with closing(sqlite3.connect(":memory:")) as con:
        data.to_sql("d", con, index=False)
        D = design_matrix(formula, con, table="d")
        local = design_matrix(formula, data)
        assert D.p == local.p
        start = len(D._log)
        np.testing.assert_array_equal(D.crossprod(), local.crossprod())
        assert len(D._log) == start + 1
