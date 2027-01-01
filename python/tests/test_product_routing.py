"""Row arithmetic for ordinary products across layouts and output shapes."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import XtX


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
    # (1+e)(1-e) - 1 = -e². Rounding the first entry alone gives 1.
    expected = np.full((1, 2), -e * e)
    assert_array_equal(scaled.T @ y, expected)
    assert_array_equal(x.T @ (w[:, None] * y), expected)
    assert_array_equal(x.crossprod(y, weights=w), expected)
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


def test_multiple_responses_with_bounded_conversion_and_exact_cancellation(monkeypatch):
    from XtX import _core

    monkeypatch.setattr(_core, "block_rows", lambda n: 2)
    x = np.array([[2.**60, 2., 1., 2., 1.], [1., 3., 4., -2., -1.],
                  [-2.**60, 1., 6., 7., 0.]])
    d = XtX.Design(dense=x)  # keep the borrowed C layout
    response = np.column_stack([np.ones(3), [1., -1., 1.]])
    expected = np.array([[1., -1.], [6., 0.], [11., 3.], [7., 11.], [0., 2.]])
    assert_array_equal(d.T @ response, expected)
    cols = [2, 4, 0, 0]
    assert_array_equal(d[:, cols].T @ response, expected[cols])
