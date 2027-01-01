"""Weighted products of views of a common design."""

import numpy as np
import pytest
from _roundoff import assert_within_roundoff

import XtX


@pytest.fixture(autouse=True)
def threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def check_weighted(got, left, w, right):
    L, R = left.astype(np.longdouble), right.astype(np.longdouble)
    expected = L.T @ (w[:, None] * R)
    absolute = abs(L).T @ (abs(w[:, None]) * abs(R))
    assert_within_roundoff(got, expected, absolute, len(w))


@pytest.mark.parametrize("order", ["C", "F"])
def test_selected_scale_and_shared_base_without_full_products(monkeypatch, order):
    from XtX import _core

    rng = np.random.default_rng(16)
    x = rng.normal(size=(1057, 32)).copy(order=order)
    X = XtX.from_array(x)
    a, b = [29, 0, 29], [3, 9]
    w = rng.normal(size=len(x))
    left, right = X[:, a], w[:, None] * X[:, b]
    assert left._parent is X and right._parent._same_base(X)
    if order == "F":
        assert np.shares_memory(X._dense, x)
    original = _core.gram_sel

    def selected(*args):
        result = original(*args)
        assert result.size <= len(a) * len(b)
        return result

    monkeypatch.setattr(_core, "gram_sel", selected)
    for parent in (left._parent, right._parent):
        monkeypatch.setattr(parent, "to_numpy", lambda: pytest.fail("Expanded the parent design"))
        monkeypatch.setattr(parent, "crossprod", lambda *args, **kw: pytest.fail("Computed the full Gram"))
    out = left.T @ right
    check_weighted(out, x[:, a], w, x[:, b])
    np.testing.assert_array_equal(out[0], out[2])


def test_selected_siblings_keep_order_and_mirror_only_equal_selections():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(91, 13))
    w = rng.normal(size=len(x))
    X = XtX.from_array(x)
    a = [11, 0, 8]
    for b in (a, a[::-1], slice(None)):
        out = X[:, a].T @ (w[:, None] * X[:, b])
        check_weighted(out, x[:, a], w, x[:, b])
        if b == a:
            np.testing.assert_array_equal(out, out.T)
    y = x[::-1].copy()
    Y = XtX.from_array(y)
    check_weighted(X[:, a].T @ (w[:, None] * Y[:, a]), x[:, a], w, y[:, a])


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
