"""Bounds of product cells when the squares of a column underflow."""

import numpy as np
import pytest

import XtX
from _sums import LEVEL, NUMERIC, assert_sums


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("small", [1e-165, 1e-200])
def test_cancelled_products_of_tiny_and_huge_columns(threads, small):
    rng = np.random.default_rng(3)
    half = rng.standard_normal((150, 6))
    sizes = np.array([small, 1e150, 1.0, small, 1e150, 1e-50])
    X = np.vstack([half, half * [1, -1, 1, -1, 1, -1]]) * sizes
    X[7] *= 1 + 1e-9
    u = rng.random(150)
    weights = np.concatenate([u, u])
    ones = np.ones(300)
    codes = np.concatenate([np.arange(150) % 3] * 2)
    F = XtX.from_blocks([dict(names=["1"]), dict(names=["a", "b"], positions=range(1, 3), codes=codes)], n=300)
    N = np.column_stack([ones, codes == 1, codes == 2]).astype(float)
    old = XtX.options(threads=threads)
    try:
        D = XtX.from_array(X)
        results = [
            (D.crossprod(), X, X, ones, NUMERIC),
            (D.crossprod(weights=weights), X, X, weights, NUMERIC),
            (D.T @ X[:, :5], X, X[:, :5], ones, NUMERIC),
            (F.crossprod(D, weights=weights * 1e120), N, X, weights * 1e120, LEVEL),
        ]
    finally:
        XtX.options(**old)
    for got, x, y, w, c in results:
        assert_sums(got, x, y, w, c=c)


@pytest.mark.parametrize("threads", [1, 3])
def test_squares_that_underflow_before_the_weight(threads):
    """x^2 is zero in double precision, but w x^2 is not."""
    x = np.resize([1.0, -2.0, 3.0], 300)
    by = np.resize([0, 1], 300)
    w = np.resize([1.0, 2.0, 4.0, 2.0], 300)
    old = XtX.options(threads=threads)
    try:
        G = np.asarray(XtX.from_array((x * 2.0**-550)[:, None]).crossprod(by=by, weights=w * 2.0**500))
    finally:
        XtX.options(**old)
    expected = [np.sum((w * x**2)[by == k]) for k in range(2)]
    assert (G.ravel() * 2.0**600).tolist() == expected
