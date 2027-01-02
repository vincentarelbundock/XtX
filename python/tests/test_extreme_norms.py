"""Certificates of product cells when the squares of a column underflow."""

from fractions import Fraction

import numpy as np
import pytest

import XtX


def exact(x, y, w):
    return sum((Fraction(float(a)) * Fraction(float(b)) * Fraction(float(c)) for a, b, c in zip(x, y, w)), Fraction(0))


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
            (D.crossprod(), X, X, ones),
            (D.crossprod(weights=weights), X, X, weights),
            (D.T @ X[:, :5], X, X[:, :5], ones),
            (F.crossprod(D, weights=weights * 1e120), N, X, weights * 1e120),
        ]
    finally:
        XtX.options(**old)
    for got, x, y, w in results:
        got = np.asarray(got)
        for i in range(x.shape[1]):
            for j in range(y.shape[1]):
                target = exact(x[:, i], y[:, j], w)
                if 1e-300 < abs(target) < 1e300:
                    assert abs(Fraction(float(got[i, j])) - target) <= abs(target) * Fraction(2) ** -26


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
