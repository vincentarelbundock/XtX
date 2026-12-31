"""Intermediate underflow or overflow must not change finite remote Gram entries."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix
from XtX import gram_diagonal

duckdb = pytest.importorskip("duckdb")


def test_product_range():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT 1e200 AS x, 1e-200 AS z, 1e-200 AS w FROM range(2)")
        X = design_matrix("~ 0 + x", con, table="d")
        Z = design_matrix("~ 0 + z", con, table="d")
        np.testing.assert_allclose((X.column("z") * X).crossprod(), [[2.]])
        np.testing.assert_allclose((Z.column("x") * Z).crossprod(), [[2.]])
        S = X.column("z") * X
        np.testing.assert_allclose(S.T @ (S.column("w")[:, None] * S), [[2e-200]])
        np.testing.assert_allclose(gram_diagonal(X.column("z") * X), [2.])
        np.testing.assert_allclose(gram_diagonal(Z.column("x") * Z), [2.])
        np.testing.assert_allclose(gram_diagonal(X, weights="w"), [2e200])
        np.testing.assert_allclose(gram_diagonal(X.column("z") * X, weights="w"), [2e-200])
        np.testing.assert_allclose((X.column("z") * X).T @ "w", [2e-200])
        D = design_matrix("~ 0 + x + z", con, table="d")
        G = D.T @ (D.column("w")[:, None] * D)
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_allclose(G[0, 1], 2e-200)
        con.execute("CREATE TABLE big AS SELECT 0.01 AS z, 1.5 AS x, 4.3e307 AS w FROM range(3)")
        D = design_matrix("~ 0 + z + x", con, table="big")
        G = D.T @ (D.column("w")[:, None] * D)
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_allclose(G[0, 1], 1.935e306)


@pytest.mark.parametrize("a,b,w", [
    (-1074, 51, 51), (51, -1074, 1023), (-1074, 51, 1023), (1, 1023, -1074), (1023, 1, -1074),
    (700, 700, -1000), (-700, -700, 1000), (-512, -512, -50), (-900, -900, 726), (3, 5, 1000)])
def test_products_of_powers_of_two_are_exact(a, b, w):
    # a * b, a * w or both leave the range of a double.
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(a DOUBLE, b DOUBLE, w DOUBLE)")
        con.execute("INSERT INTO d VALUES (?, ?, ?)", [2.**a, 2.**b, -2.**w])
        D = design_matrix("~ 0 + a + b", con, table="d")
        with np.errstate(over="ignore", under="ignore"):
            want = -np.ldexp(1., np.add.outer([a, b], [a, b]) + w)
        np.testing.assert_array_equal(D.T @ (D.column("w")[:, None] * D), want)
        np.testing.assert_array_equal(gram_diagonal(D, weights="w"), np.diag(want))


def test_products_with_a_subnormal_value_keep_their_digits():
    # a * b and a * w are subnormal, with 28 bits: only b * w keeps the result right.
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(a DOUBLE, b DOUBLE)")
        con.execute("INSERT INTO d VALUES (?, ?)", [2.**-1074, 2.**27 + .5])
        D = design_matrix("~ 0 + a + b", con, table="d")
        np.testing.assert_allclose((D.T @ (D.column("b")[:, None] * D))[0, 1], (2.**27 + .5)**2 * 2.**-1074, rtol=1e-15)


@pytest.mark.parametrize("a,b,w,want", [
    (np.inf, 1e-200, 1e-200, np.inf), (1e-200, np.inf, 1e-200, np.inf), (1e-200, 1e-200, np.inf, np.inf),
    (0., 1e200, 1e200, 0.), (1e200, 0., 1e200, 0.), (1e200, 1e200, 0., 0.), (np.inf, 0., 1e200, np.nan)])
def test_zero_and_infinite_values_among_extreme_ones(a, b, w, want):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(a DOUBLE, b DOUBLE, w DOUBLE)")
        con.execute("INSERT INTO d VALUES (?, ?, ?)", [a, b, w])
        for formula in ("~ 0 + a + b", "~ 0 + b + a"):
            D = design_matrix(formula, con, table="d")
            np.testing.assert_equal((D.T @ (D.column("w")[:, None] * D))[0, 1], want)


@pytest.mark.parametrize("formula", ["~ x + z + i", "~ f * x + g + z", "~ x * z + f", "~ x:z + f:x"])
@pytest.mark.parametrize("extreme", [False, True])
def test_extreme_rows_send_the_scan_again(formula, extreme):
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"f": list("abc") * 20, "g": list("uv") * 30, "i": [1, 2, 3, 4] * 15})
    for name in "xzwsy":
        d[name] = rng.uniform(0.1, 1, len(d))
    if extreme:
        d.loc[7, ["x", "z", "w", "y"]] = 1e200, 3e-200, 1e-190, 1e180
        d.loc[8, "s"] = 1e-300
    M = np.asarray(design_matrix(formula, d))
    w, s, y = (d[[name]].to_numpy() for name in "wsy")

    def same(a, b):
        with np.errstate(invalid="ignore"):
            assert np.all((a == b) | (np.abs(a - b) <= 1e-12 * np.abs(b)))

    with duckdb.connect() as con, np.errstate(over="ignore"):
        con.execute("CREATE TABLE t AS SELECT * FROM d")
        D = design_matrix(formula, con, table="t")
        assert D.p == M.shape[1]  # (reads the levels)
        start = len(D._log)
        same(D.T @ (D.column("w")[:, None] * D), M.T @ (w * M))
        assert len(D._log) - start == 1 + extreme
        S = D.column("s") * D
        same(D.crossprod(), M.T @ M)
        same(S.crossprod(), (s * M).T @ (s * M))
        same(S.T @ (S.column("w")[:, None] * S), (s * M).T @ (w * s * M))
        same(gram_diagonal(D, weights="w"), (w * M**2).sum(axis=0))
        same(np.asarray(D.T @ "y").ravel(), (M.T @ y).ravel())
        out = XtX.design_fuse(w=lambda: D.T @ (D.column("w")[:, None] * D), s=lambda: S.crossprod(), t=lambda: D.sum())
        same(out["w"], M.T @ (w * M))
        same(out["s"], (s * M).T @ (s * M))
        same(out["t"], M.sum(axis=0))


def test_equal_products_of_interactions_are_one_sum():
    names = [f"x{j}" for j in range(1, 7)]
    formula = "~ (" + " + ".join(names) + ")**2"
    rng = np.random.default_rng(5)
    d = pd.DataFrame(rng.normal(size=(50, 6)), columns=names)
    with duckdb.connect() as con:
        con.execute("CREATE TABLE t AS SELECT * FROM d")
        D = design_matrix(formula, con, table="t")
        M = np.asarray(design_matrix(formula, d))
        np.testing.assert_allclose(D.crossprod(), M.T @ M, rtol=1e-12, atol=1e-12)
        # One sum for each product of powers of the names (168), the rows, and those out of range.
        assert con.execute(D._log[-1]).df().shape[1] == 170
