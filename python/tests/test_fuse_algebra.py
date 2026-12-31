"""The intercept, products and column summaries can reuse the same aggregates."""

import numpy as np
import pytest
from formulaic import model_matrix

import XtX

duckdb = pytest.importorskip("duckdb")


def test_shared_moments():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1, 2), (2, 3), (3, -5), (4, 0), (5, 1)) t(x,y)")
        D = model_matrix("~x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        y = D.column("y")
        n = len(D._log)
        z = XtX.design_fuse(A=lambda: D.crossprod(), b=lambda: D.T @ y,
                            ss=lambda: (y ** 2).sum(), s=lambda: y.sum(), m=lambda: y.mean())
        sql, = D._log[n:]
        # Six entries of the augmented Gram matrix and the missing-value check.
        assert 0 < sql.count(" AS __xtx_a") <= 7
        np.testing.assert_allclose([z["ss"], z["s"], z["m"]], [39, 1, 0.2])
        np.testing.assert_allclose(z["b"], [1, -2])

        e = y - D @ np.array([1., 1.])
        z = XtX.design_fuse(A=lambda: D.T @ ((e ** 2)[:, None] * D), ss=lambda: (e ** 2).sum())
        np.testing.assert_allclose(z["ss"], z["A"][0, 0])
        assert "* cast(1 AS DOUBLE)" not in D._log[-1]


def test_repeated_augmented_columns():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1, 2, 4, 5, 0), (3, 4, 2, -1, -2)) t(x,v,z,y,w)")
        D = model_matrix("~x+v+z", con.table("d"), materializer=XtX.FormulaicMaterializer)
        x, v, z, y, w = (D.column(col) for col in "xvzyw")
        A = XtX.column_stack([x, v, x, z, y])
        B = np.array([[1., 2., 1., 4., 5.], [3., 4., 3., 2., -1.]])
        n = len(D._log)
        S = XtX.design_fuse(S=lambda: A.T @ (w * A))["S"]
        sql, = D._log[n:]
        assert sql.count(" AS p") == 16
        np.testing.assert_allclose(S, B.T @ (np.array([[0.], [-2.]]) * B))
        np.testing.assert_allclose(A.T @ A, B.T @ B)
        np.testing.assert_allclose(A.T @ y, B.T @ B[:, -1])
        assert not XtX._core.sql_repeatable("CAST(random() AS DOUBLE)")
        assert not XtX._core.sql_repeatable("my_function(s.x)")

        mixed = model_matrix("~x + C(v)", con.table("d"), materializer=XtX.FormulaicMaterializer)
        repeated = XtX.column_stack([mixed, mixed])
        assert repeated._sql[:mixed.p] == repeated._sql[mixed.p:]
        np.testing.assert_allclose(repeated.T @ repeated, np.tile(mixed.crossprod(), (2, 2)))

        con.execute("CREATE TABLE edges AS SELECT 1e-200 x, 1e200 z, 1e200 w, NULL::DOUBLE y")
        D = model_matrix("~x+z", con.table("edges"), materializer=XtX.FormulaicMaterializer)
        y, w = D.column("y"), D.column("w")
        A = XtX.column_stack([D, D, y, y])
        S = A.T @ (w * A)
        assert np.isinf(S[1, 2]) and np.isfinite(S[2, 1])
        assert np.isnan(S[-2:, :]).all() and np.isnan(S[:, -2:]).all()
