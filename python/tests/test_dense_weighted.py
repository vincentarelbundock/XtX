"""Dense weighted contractions through ordinary dispatch and prepared steps."""

import numpy as np
import pytest

import XtX
from XtX import design_prepare
from _sums import assert_sums


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield
    finally:
        XtX.options(**old)


def weighted(X, b, w):
    eta = X @ b
    return dict(total=np.sum(eta), gram=X.T @ (w[:, None] * X))


def grams(X, w):
    D = XtX.from_array(X)
    step = design_prepare(weighted, D, rows=["w"])
    for G in (D.T @ (w[:, None] * D), D.crossprod(weights=w),
              step(b=np.zeros(D.p), w=w)["gram"]):
        assert G.shape == (D.p, D.p)
        np.testing.assert_array_equal(G, G.T)
        yield G


@pytest.mark.parametrize("kind", ["positive", "zero", "signed"])
def test_dense_weighted_panels(kind):
    # Cross both tile and 65536-row chunk boundaries, with a short final panel.
    rng = np.random.default_rng(43)
    X = rng.normal(size=(65539, 9))
    w = rng.uniform(.1, 2., size=2 * len(X))[::2]
    if kind == "zero":
        w.fill(0.)
    elif kind == "signed":
        w[1::2] *= -1
        w[::7] = 0.
    expected = X.T @ (w[:, None] * X)
    for G in grams(X, w):
        np.testing.assert_allclose(G, expected, rtol=2e-12, atol=2e-10)


def test_two_exact_terms_cancel_to_one():
    # Splitting 2 across the columns as sqrt(2) pollutes the low bit.
    X = np.array([[1., 2.**52], [1., 1. - 2.**53]])
    for G in grams(X, np.array([2., 1.])):
        assert G[0, 1] == 1.


def test_tiny_signed_weights_survive_reduction():
    w = np.array([1., 2.**-768, -2.**-900, 2.**-1074])
    for G in grams(np.eye(len(w)), w):
        np.testing.assert_array_equal(G, np.diag(w))


def test_different_designs_are_not_mirrored():
    X = np.array([[1., 2.], [1., -3.], [1., 1.]])
    Y = X[:, ::-1].copy()
    w = np.array([3., .5, 1.])
    D, E = XtX.from_array(X), XtX.from_array(Y)
    expected = X.T @ (w[:, None] * Y)
    assert not np.array_equal(expected, expected.T)
    np.testing.assert_array_equal(D.T @ (w[:, None] * E), expected)
    np.testing.assert_array_equal(D.crossprod(E, weights=w), expected)


def test_nonfinite_weight_follows_host_contract():
    X = np.array([[1., 0.], [1., 2.]])
    D = XtX.from_array(X)
    w = np.array([np.inf, 1.])
    with np.errstate(invalid="ignore"):
        expected = X.T @ (w[:, None] * X)
        np.testing.assert_array_equal(D.T @ (w[:, None] * D), expected)
        np.testing.assert_array_equal(D.crossprod(weights=w), expected)
    step = design_prepare(weighted, D, rows=["w"])
    with pytest.raises(ValueError, match="non-finite"):
        step(b=np.zeros(2), w=w)
    np.testing.assert_array_equal(step(b=np.zeros(2), w=np.ones(2))["gram"], X.T @ X)


@pytest.mark.parametrize("p", [31, 32, 33, 65])
def test_weighted_strip_boundaries_and_views(p):
    rng = np.random.default_rng(p)
    A = rng.normal(size=(1027, p * 2))[:, ::2]
    w = rng.normal(size=len(A))
    copy, original = A.copy(), w.copy()
    ref = A.T @ (w[:, None] * A)
    for G in grams(A, w):
        np.testing.assert_allclose(G, ref, atol=1e-11)
    np.testing.assert_array_equal(copy, A)
    np.testing.assert_array_equal(original, w)


def test_product_with_an_extreme_scaled_entry():
    for k in (-1, 1):
        A = np.array([[2.**(-350 * k), 2.**(350 * k)]])
        X = XtX.from_array(A)
        w = np.array([-2.**(1000 * k)])
        for G in (X.T @ (w[:, None] * X), X.crossprod(weights=w)):
            assert G[0, 1] == G[1, 0]
            # w y overflows for k = 1, and the cell is exact. For k = -1 it underflows.
            assert_sums(G, A, A, w)
            assert k == -1 or G[0, 1] == w[0]


def test_last_panel_checks_invalid_inputs_and_result_overflow():
    from XtX import _core

    # A constant weight uses the general row accumulator. Keep the last
    # entry isolated so a dropped tiny contribution would be observable.
    M = np.ones((65539, 3), order="F")
    M[:, -1] = 0.
    ops = np.array([[2, 0, -1]], dtype=np.intc)
    results = np.array([[0, 0, 0, 0]], dtype=np.intc)
    threads = XtX.options()["threads"]

    def run(last):
        M[-1, -1] = last
        return _core.tile_expr((M,), (1.,), ops, results, threads)

    for invalid in (np.nan, np.inf, 1e300):
        assert run(invalid) is None
        assert _core.tile_expr((M,), (np.ones(len(M)),), ops, results, threads) is None
    for last in (1e-300, 1.):
        gram, = run(last)
        np.testing.assert_array_equal(gram, [[len(M), len(M), last],
                                             [len(M), len(M), last],
                                             [last, last, last * last]])


def test_only_the_diagonal_overflows_after_cancellation():
    X = XtX.from_array([[2.**-6, 2.**1000], [-2.**23, 2.**1000], [2.**-6, 2.**1000]])
    w = np.array([2.**29, 1., 2.**29])
    # Scaling the second column first would overflow before cancellation.
    for G in (X.T @ (w[:, None] * X), X.crossprod(weights=w)):
        assert G[0, 1] == G[1, 0] == 2.**1023
        assert np.isposinf(G[1, 1])
