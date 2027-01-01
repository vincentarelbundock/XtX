"""Weighted products of views of a common design."""

import numpy as np
import pytest

import XtX


@pytest.fixture(autouse=True)
def threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def test_selected_scale_and_shared_base_reach_native_kernel(monkeypatch):
    from XtX import _core

    original = _core.gram_sel
    calls = []

    def record(a, b, weights, *args):
        calls.append((a, b, weights))
        return original(a, b, weights, *args)

    monkeypatch.setattr(_core, "gram_sel", record)
    rng = np.random.default_rng(16)
    x = rng.normal(size=(1057, 32))
    X = XtX.from_array(x)
    a, b = [29, 0, 29], [3, 9]
    w = rng.normal(size=len(x))
    out = X[:, a].T @ (w[:, None] * X[:, b])
    np.testing.assert_allclose(out, x[:, a].T @ (w[:, None] * x[:, b]), atol=1e-11)
    # xtx_rows_gram_sel promotes a single scale to a triple product.
    # Preserve which side was scaled and share the borrowed base handle.
    (left, right, weights), = calls
    assert left[0] is right[0] and left[1] is None and weights is None
    np.testing.assert_array_equal(left[4], a)
    np.testing.assert_array_equal(right[4], b)
    np.testing.assert_array_equal(right[1], w)


def test_selected_siblings_keep_order_and_mirror_only_equal_selections():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(91, 13))
    w = rng.normal(size=len(x))
    X = XtX.from_array(x)
    a = [11, 0, 8]
    for b in (a, a[::-1], slice(None)):
        out = X[:, a].T @ (w[:, None] * X[:, b])
        np.testing.assert_allclose(out, x[:, a].T @ (w[:, None] * x[:, b]), atol=1e-12)
        if b == a:
            np.testing.assert_array_equal(out, out.T)
    y = x[::-1].copy()
    Y = XtX.from_array(y)
    np.testing.assert_allclose(X[:, a].T @ (w[:, None] * Y[:, a]),
                               x[:, a].T @ (w[:, None] * y[:, a]), atol=1e-12)


def test_selected_scale_preserves_range_and_cancellation():
    x = np.array([[2.**-350, 2.**350], [2.**-350, 2.**350]])
    X = XtX.from_array(x)
    w = np.array([2.**1000, -2.**999])
    out = X[:, [0]].T @ (w[:, None] * X[:, [1]])
    np.testing.assert_array_equal(out, [[2.**999]])


def test_selected_scale_keeps_right_operand_order_at_overflow():
    # (w * x) * y rounds to infinity, x * (w * y) rounds to DBL_MAX.
    h = 2.**-53
    x, y = 2 * (1 + 10 * h), np.ldexp(2 / 3 - 7 * h, 1023)
    X = XtX.from_array(np.array([[x, y], [x, y]]))
    w = np.array([1.5, 0.])
    a, b = X[:, [0]], w[:, None] * X[:, [1]]
    top = np.finfo(float).max
    np.testing.assert_array_equal(a.T @ b, [[top]])
    np.testing.assert_array_equal(a.crossprod(b, by=np.array([0, 1])), [[[top]], [[0.]]])
    np.testing.assert_array_equal((X.T @ b)[0], [top])
