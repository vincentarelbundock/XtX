"""Few rows and many columns: threads share the columns of one result."""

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
