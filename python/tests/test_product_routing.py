"""Row arithmetic for ordinary products across layouts and output shapes."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import XtX
from _sums import assert_sums


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield
    finally:
        XtX.options(**old)


def test_unpaired_weight_and_completed_scales_have_different_rounding():
    e = 2.**-27
    x = XtX.from_array(np.array([[1. + e], [-1.]]))
    ones = np.ones((2, 2))
    y = XtX.from_array(ones)
    w = np.array([1. - e, 1.])
    scaled = w[:, None] * x
    # (1+e)(1-e) - 1 = -e². Rounding the first entry alone gives 0. A
    # weight is a third factor, whose product may round or not.
    for got in (scaled.T @ y, x.T @ (w[:, None] * y), x.crossprod(y, weights=w)):
        assert_sums(got, np.asarray(x), ones, w)
    assert_array_equal(scaled.T @ ones, [[0., 0.]])
    assert_array_equal(scaled.T @ ones[:, 0], [0.])
    assert_array_equal(scaled.crossprod(y, weights=np.ones(2)), [[0., 0.]])


def test_mixed_owned_and_borrowed_columns_revalidate_for_every_product():
    f = np.array([0, 1, 0, 1])
    levels = XtX.from_blocks([dict(names=["a", "b"], codes=f)], n=4)
    v = np.arange(1., 5.)[:, None]
    d = XtX.column_stack([levels, v])
    response = np.array([[1., 0.], [-1., 1.], [2., 3.], [0., 1.]])
    for value in (1., np.inf, np.nan, -4.):
        v[0, 0] = value
        a = np.column_stack([f == 0, f == 1, v])
        with np.errstate(invalid="ignore"):
            assert_array_equal(d.T @ d, a.T @ a)
            assert_array_equal(d.T @ response, a.T @ response)
            assert_array_equal(d.T @ response[:, 1], a.T @ response[:, 1])
            assert_array_equal(d.sum(), a.sum(0))
            assert_array_equal(d[:, [2, 0]].T @ d, a[:, [2, 0]].T @ a)


def test_selected_group_order_empty_and_omitted_rows():
    values = np.array([[2., 1.], [3., -2.], [4., 5.], [6., 7.]])
    d = XtX.from_array(values)
    x = d * np.array([2., -1., 3., 4.])
    w = np.array([1., np.nan, -1., 2.])
    codes = np.array([2, 0, 2, 1])
    by = XtX.design_groups(d, codes, levels={"key": [0, 1, 2, 3]})
    cols = [1, 0, 1]
    a = values * np.array([[2.], [-1.], [3.], [4.]])
    blocks = []
    for key in (2, 3, 1):
        rows = codes == key
        blocks.append(a[rows][:, cols].T @ (w[rows, None] * a[rows]))
    expected = np.stack(blocks)
    assert_array_equal(x[:, cols].crossprod(w[:, None] * x, by=by, groups=[2, 3, 1]), expected)
    assert_array_equal(x.crossprod(x[:, cols], by=by, groups=[2, 3, 1], weights=w),
                       expected.swapaxes(1, 2))
    assert x.crossprod(by=by, groups=np.empty(0, dtype=int)).shape == (0, 2, 2)


def test_multiple_responses_with_bounded_conversion_and_cancellation(monkeypatch):
    from XtX import _core

    monkeypatch.setattr(_core, "block_rows", lambda n: 2)
    x = np.array([[2.**60, 2., 1., 2., 1.], [1., 3., 4., -2., -1.],
                  [-2.**60, 1., 6., 7., 0.]])
    d = XtX.Design(dense=x)  # keep the borrowed C layout
    response = np.column_stack([np.ones(3), [1., -1., 1.]])
    got = d.T @ response
    assert_sums(got, x, response)
    # No rounding in the columns of small integers.
    expected = np.array([[6., 0.], [11., 3.], [7., 11.], [0., 2.]])
    assert_array_equal(got[1:], expected)
    cols = [2, 4, 0, 0]
    selected = d[:, cols].T @ response
    assert_sums(selected, x[:, cols], response)
    assert_array_equal(selected[:2], expected[[1, 3]])


def test_overflowing_gram_preserves_repaired_cells_and_selected_score():
    def products(X, u, w):
        return dict(score=X.T @ u, gram=X.T @ (w[:, None] * X))

    # Disjoint columns isolate overflow, cancellation, and underflow.
    # Each last-column product is half a quantum or less, and can be lost.
    q = 2.**-1074
    A = np.array([[2., 0., 0.], [0., 1., 0.], [0., 1., 0.],
                  [0., 1., 0.], [0., 0., .5], [0., 0., .5]], order="F")
    X = XtX.from_array(A)
    u = np.array([.5, 2.**100, 1., -2.**100, q, q])
    w = np.array([np.finfo(float).max, 2.**100, 1., -2.**100, 2*q, 2*q])
    gram = X.T @ (w[:, None] * X)
    assert gram[0, 0] == np.inf
    assert_sums(gram, A, A, w)
    assert_sums(X.T @ u, A, u)
    step = XtX.design_prepare(products, X, rows=("u", "w"), coefficients=None)
    before = step(u=u, w=w, outputs="score")["score"]
    assert_sums(before, A, u)
    for requested in ("gram", ("score", "gram"), ("gram", "score")):
        with pytest.raises(ValueError, match="non-finite|overflow"):
            step(u=u, w=w, outputs=requested)
        assert step(u=u, w=w, outputs="score")["score"].tobytes() == before.tobytes()
    safe = w.copy()
    safe[0] = .25
    both = step(u=u, w=safe)
    assert_sums(both["gram"], A, A, safe)
    assert both["score"].tobytes() == before.tobytes()


@pytest.mark.parametrize("k", [129, 130])
def test_late_nonfinite_column_preserves_completed_products(k):
    # The first instruction batch has 128 columns. A declined suffix can
    # be either one vector or a rectangle. Check offsets in both directions.
    codes = np.array([0, 1, 0, 1, 1])
    x = np.eye(2)[codes]
    d = XtX.from_blocks([dict(names=["a", "b"], codes=codes)], n=len(codes))
    y = np.arange(len(codes)*k, dtype=float).reshape(len(codes), k)
    b = np.arange(2*k, dtype=float).reshape(2, k)
    y[0, -1] = b[0, -1] = np.inf
    with np.errstate(invalid="ignore"):
        assert_array_equal(d.T @ y, x.T @ y)
        assert_array_equal(d @ b, x @ b)


def test_direct_selection_is_checked_before_narrowing():
    a = np.arange(12.).reshape(4, 3)
    x = XtX.from_array(a)
    selected = XtX.DesignColumns(x, [-1, 0, -1])
    expected = a[:, [-1, 0, -1]]
    assert_array_equal(selected @ np.ones(3), expected.sum(1))
    assert_array_equal(selected.crossprod(), expected.T @ expected)
    with pytest.raises(IndexError, match="Column"):
        XtX.DesignColumns(x, np.array([2**64 - 1], dtype=np.uint64))
    selected._cols = np.array([2**32, 0, 1], dtype=np.uint64)
    with pytest.raises(IndexError, match="Column"):
        selected.crossprod()
