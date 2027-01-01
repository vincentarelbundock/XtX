"""Dense rectangular products, with references independent of BLAS."""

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


def check_product(A, B, expected):
    X, Y = XtX.from_array(A), XtX.from_array(B)
    assert_array_equal(X.T @ B, expected)
    assert_array_equal(X.T @ Y, expected)
    assert_array_equal(Y.T @ X, expected.T)


def test_complete_tiles_and_short_tail():
    n = 16387
    i = np.arange(n)[:, None]
    A = np.asfortranarray(((i * 7 + np.arange(11)) % 29 - 14) / 8)
    B = np.asfortranarray(((i * 13 + np.arange(5)) % 23 - 11) / 4)
    A[0] = A[-1] = np.arange(1, 12)
    B[:, 0] = 1.
    B[:, 1] = 0.
    B[n // 2, 1] = 1.
    # The first and last rows cancel in these columns. Removing them
    # before summation leaves only small, exactly representable terms.
    B[[0, -1], :2] = 0.
    expected = np.column_stack([(A * y[:, None]).sum(axis=0) for y in B.T])
    B[0, :2], B[-1, :2] = 2.**60, -2.**60
    check_product(A, B, expected)


def test_overflow_and_underflow_repair_only_the_affected_cells():
    n = 8195
    A = np.zeros((n, 4), order="F")
    B = np.zeros((n, 2), order="F")
    # Opposite overflowing products leave 3. The other two columns
    # overflow for real. The two tiny products add to one subnormal.
    A[0, :2] = 2.**700
    A[-1, [0, 3]] = -2.**700
    B[[0, -1], 0] = 2.**400
    A[4096, 0] = 3.
    B[4096] = [1., -2.]
    A[-3:-1, 2] = 2.**-600
    B[-3:-1, 1] = 2.**-475
    B[-1, 1] = 2.**-700
    expected = np.array([[3., -7.], [np.inf, 0.], [0., 2.**-1074], [-np.inf, -1.]])
    check_product(A, B, expected)
