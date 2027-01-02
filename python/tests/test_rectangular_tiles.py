"""Dense rectangular products, with references independent of BLAS."""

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


def check_product(A, B, expected):
    """Cells without an expected value have the bound of their exact sum."""
    X, Y = XtX.from_array(A), XtX.from_array(B)
    exact = ~np.isnan(expected)
    for got in (X.T @ B, X.T @ Y, (Y.T @ X).T):
        assert_array_equal(got[exact], expected[exact])
        for i, j in np.argwhere(~exact):
            assert_sums(got[i, j], A[:, i], B[:, j])


def test_complete_tiles_and_short_tail():
    n = 16387
    i = np.arange(n)[:, None]
    A = np.asfortranarray(((i * 7 + np.arange(11)) % 29 - 14) / 8)
    B = np.asfortranarray(((i * 13 + np.arange(5)) % 23 - 11) / 4)
    A[0] = A[-1] = np.arange(1, 12)
    B[:, 0] = 1.
    B[:, 1] = 0.
    B[n // 2, 1] = 1.
    # The first and last rows cancel in these columns. The others have
    # only small, exactly representable terms.
    expected = np.column_stack([(A * y[:, None]).sum(axis=0) for y in B.T])
    B[0, :2], B[-1, :2] = 2.**60, -2.**60
    expected[:, :2] = np.nan
    check_product(A, B, expected)


def test_overflow_and_underflow_stay_in_the_affected_cells():
    n = 8195
    A = np.zeros((n, 4), order="F")
    B = np.zeros((n, 2), order="F")
    # Opposite overflowing products leave 3. The other two columns
    # overflow for real. The two tiny products can underflow.
    A[0, :2] = 2.**700
    A[-1, [0, 3]] = -2.**700
    B[[0, -1], 0] = 2.**400
    A[4096, 0] = 3.
    B[4096] = [1., -2.]
    A[-3:-1, 2] = 2.**-600
    B[-3:-1, 1] = 2.**-475
    B[-1, 1] = 2.**-700
    expected = np.array([[3., -7.], [np.inf, 0.], [0., np.nan], [-np.inf, -1.]])
    check_product(A, B, expected)


@pytest.mark.parametrize("q", [95, 96, 97])
def test_shared_strips_with_and_without_scaling(q):
    # Four workers can share the columns starting at eight 12-column
    # strips. Include a short final strip, and several row tiles.
    i = np.arange(4099)[:, None]
    a = np.asfortranarray((i + np.arange(16)) % 7 - 3, dtype=float)
    b = np.asfortranarray((i + np.arange(q)) % 7 - 3, dtype=float)
    x, y = XtX.from_array(a), XtX.from_array(b)
    for w in (None, np.where(i[:, 0] % 2, -1., 1.)):
        values = b[:, :7] if w is None else b[:, :7] * w[:, None]
        ref = np.column_stack([(a * col[:, None]).sum(axis=0) for col in values.T])
        assert_array_equal(x.crossprod(y, weights=w), ref[:, np.arange(q) % 7])
