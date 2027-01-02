"""Few rows and many columns: threads share the columns of one result."""

import math

import numpy as np
import pytest

import XtX


def close_to(a, b, X, Y, w=1.0):
    size = np.sqrt(np.outer(np.abs(w) @ X**2, np.abs(w) @ Y**2))
    assert np.all(np.abs(a - b) <= 1e-13 * size)


@pytest.mark.parametrize("n", [700, 3000])
@pytest.mark.parametrize("threads", [1, 2, 3])
def test_products_by_columns_and_by_rows_agree_with_numpy(n, threads):
    rng = np.random.default_rng(48)
    M = rng.standard_normal((n, 290))
    M[:, 2] = M[:, 1] * np.resize([1.0, -1.0], n)
    X, Y = M[:, :150], M[:, 150:]
    w, one = rng.standard_normal(n), np.ones(n)
    Dx, Dy = XtX.from_array(X), XtX.from_array(Y)
    old = XtX.options(threads=threads)
    try:
        G = np.asarray(Dx.T @ Dx)
        H = np.asarray(Dx.T @ (w[:, None] * Dx))
        K = np.asarray(Dx.T @ Dy)
    finally:
        XtX.options(**old)
    close_to(G, X.T @ X, X, X, one)
    np.testing.assert_array_equal(G, G.T)
    close_to(H, X.T @ (w[:, None] * X), X, X, w)
    np.testing.assert_array_equal(H, H.T)
    close_to(K, X.T @ Y, X, Y, one)


@pytest.mark.parametrize("threads", [1, 2])
def test_many_groups_add_each_column_in_its_own_table(threads):
    rng = np.random.default_rng(7)
    n = 30_000
    X, w = rng.standard_normal((n, 20)), rng.standard_normal(n)
    levels, codes = np.unique(rng.integers(100_000, size=n), return_inverse=True)
    expected = np.zeros((len(levels), 20))
    np.add.at(expected, codes, w[:, None] * X)
    old = XtX.options(threads=threads)
    try:
        out = XtX.design_statistic(XtX.from_array(X), "sum", by=codes, weights=w).values
    finally:
        XtX.options(**old)
    np.testing.assert_allclose(out, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("threads", [1, 4])
def test_columns_of_one_sign_and_groups_without_terms(threads):
    rng = np.random.default_rng(11)
    n = 6000
    B = np.maximum(0, 1 - np.abs(rng.random(n)[:, None] - np.linspace(0, 1, 10)) * 8) ** 12
    exact = np.array([[math.fsum(B[:, i] * B[:, j]) for j in range(10)] for i in range(10)])
    assert exact[exact > 0].min() < 1e-16 * exact.max()
    D = (rng.random((n, 6)) < 0.05).astype(float)
    u = rng.standard_normal(n)
    _, codes = np.unique(rng.integers(1500, size=n), return_inverse=True)
    sums, terms = np.zeros((codes.max() + 1, 6)), np.zeros((codes.max() + 1, 6))
    np.add.at(sums, codes, u[:, None] * D)
    np.add.at(terms, codes, D)
    old = XtX.options(threads=threads)
    try:
        G = np.asarray(XtX.from_array(B).crossprod())
        S = XtX.design_statistic(u[:, None] * XtX.from_array(D), "sum", by=codes).values
    finally:
        XtX.options(**old)
    np.testing.assert_allclose(G, exact, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(G, G.T)
    np.testing.assert_allclose(S, sums, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(S == 0, terms == 0)
