"""Integer factors are grouped as integers in DuckDB: levels, products, sums and predictions are exact at any width."""
import numpy as np
import pytest
from _frames import design_matrix

import XtX

duckdb = pytest.importorskip("duckdb")


@pytest.mark.parametrize("ty, base", [("INTEGER", 99999), ("BIGINT", 2**53), ("BIGINT", -2**63), ("HUGEINT", 2**100),
                                      ("UBIGINT", 2**64 - 3), ("UTINYINT", 0)])
def test_integer_levels_are_exact(ty, base):
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t AS SELECT CAST({base}::HUGEINT + i % 3 AS {ty}) AS k, i % 2 AS g, i + 0.5 AS x "
                f"FROM range(12) AS r(i)")
    con.execute("INSERT INTO t VALUES (NULL, 1, 7)")
    i = np.arange(12)
    x = i + 0.5
    K = (i[:, None] % 3 == np.arange(3)).astype(float)
    X = np.column_stack([K, x[:, None] * K])
    D = design_matrix("~ 0 + C(k) + C(k):x", con, table="t")
    assert D.columns[:3] == [f"C(k)[{base + j}]" for j in range(3)]
    by = np.array([X[i % 2 == j].sum(0) for j in range(2)])
    out = XtX.design_fuse(a=lambda: D.crossprod(), s=lambda: D.sum(), y=lambda: D.T @ "x",
                          by=lambda: np.asarray(XtX.design_statistic(D, "sum", by="g")))
    for r in (out, {"a": D.crossprod(), "s": D.sum(), "y": D.T @ "x",
                    "by": np.asarray(XtX.design_statistic(D, "sum", by="g"))}):
        np.testing.assert_array_equal(r["a"], X.T @ X)
        np.testing.assert_array_equal(r["s"], X.sum(0))
        np.testing.assert_array_equal(np.ravel(r["y"]), X.T @ x)
        np.testing.assert_array_equal(r["by"], by)
    fit = X @ np.arange(1.0, 7.0)
    np.testing.assert_allclose((D @ np.arange(1.0, 7.0)).sum(), fit.sum())
