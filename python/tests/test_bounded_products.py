"""A range proof can remove the scaling fallback for a weighted Gram matrix."""

import numpy as np
import pytest
from _frames import design_matrix

duckdb = pytest.importorskip("duckdb")


def test_bounded_products():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(x INTEGER, z DECIMAL(10, 2), w DOUBLE)")
        con.execute("INSERT INTO d VALUES (2, -1.5, 3), (0, 1, 5), (NULL, 1, 2)")
        D = design_matrix("~ x + z", con, table="d")
        X = np.array([[1, 2, -1.5], [1, 0, 1]])
        np.testing.assert_allclose(D.crossprod(weights="w"), X.T @ np.diag([3, 5]) @ X)
        assert "isfinite(" not in D._log[-1]
        relation = design_matrix("~ x + z", con.table("d"))
        np.testing.assert_allclose(relation.crossprod(weights="w"), X.T @ np.diag([3, 5]) @ X)
        assert "isfinite(" not in relation._log[-1]
        E = design_matrix("~ I(x + 1)", con, table="d")
        E.crossprod(weights="w")
        assert "isfinite(" in E._log[-1]


@pytest.mark.parametrize("x, w", [(1e200, 1e-200), (1e-200, 1e200)])
def test_unbounded_products(x, w):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(x DOUBLE, w DOUBLE)")
        con.execute("INSERT INTO d VALUES (?, ?)", [x, w])
        D = design_matrix("~ 0 + x", con, table="d")
        np.testing.assert_allclose(D.crossprod(weights="w"), [[x]], atol=0)
        assert "isfinite(" in D._log[-1]


@pytest.mark.parametrize("a,b,w", [(-1074, 51, 51), (51, -1074, 1023), (1, 1023, -1074), (-512, -512, -50)])
def test_weighted_pair_fixed_shifts(a, b, w):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(a DOUBLE, b DOUBLE, w DOUBLE)")
        con.execute("INSERT INTO d VALUES (?, ?, ?)", [2.**a, 2.**b, -2.**w])
        d = design_matrix("~ 0 + a + b", con, table="d")
        result = d.crossprod(weights="w")
        assert result[0, 1] == result[1, 0] == -(2.**(a + b + w))
        assert "log2(" not in d._log[-1]
