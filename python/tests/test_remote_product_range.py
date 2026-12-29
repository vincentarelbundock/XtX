"""Intermediate underflow or overflow must not change finite remote Gram entries."""

import numpy as np
import pytest

from _frames import design_matrix
from XtX import gram_diagonal

duckdb = pytest.importorskip("duckdb")


@pytest.mark.parametrize("mode", ["never", "always"])
def test_product_range(mode):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT 1e200 AS x, 1e-200 AS z, 1e-200 AS w FROM range(2)")
        X = design_matrix("~ 0 + x", con, table="d", compress=mode)
        Z = design_matrix("~ 0 + z", con, table="d", compress=mode)
        np.testing.assert_allclose((X.column("z") * X).crossprod(), [[2.]])
        np.testing.assert_allclose((Z.column("x") * Z).crossprod(), [[2.]])
        np.testing.assert_allclose((X.column("z") * X).crossprod(weights="w"), [[2e-200]])
        np.testing.assert_allclose(gram_diagonal(X.column("z") * X), [2.])
        np.testing.assert_allclose(gram_diagonal(Z.column("x") * Z), [2.])
        np.testing.assert_allclose(gram_diagonal(X, weights="w"), [2e200])
        np.testing.assert_allclose(gram_diagonal(X.column("z") * X, weights="w"), [2e-200])
        np.testing.assert_allclose((X.column("z") * X).T @ "w", [2e-200])
        D = design_matrix("~ 0 + x + z", con, table="d", compress=mode)
        G = D.crossprod(weights="w")
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_allclose(G[0, 1], 2e-200)
        con.execute("CREATE TABLE big AS SELECT 0.01 AS z, 1.5 AS x, 4.3e307 AS w FROM range(3)")
        D = design_matrix("~ 0 + z + x", con, table="big", compress=mode)
        G = D.crossprod(weights="w")
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_allclose(G[0, 1], 1.935e306)
