"""Predictions use each requested occurrence of a column."""

import numpy as np
from numpy.testing import assert_array_equal as same
import pytest

import XtX


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("cols,b", [
    ([1, 1, 1], [2.**60, 1., -2.**60]),
    ([1, 0, 1, 0, 1], [2.**60, 2., 1., -2., -2.**60]),
])
def test_repeated_coefficients_preserve_cancellation(cols, b):
    # In exact arithmetic all but one copy of column 1 cancel.
    # Adding coefficients in binary64 before prediction loses the unit.
    A = np.array([[2., -3.], [4., 1.], [5., 0.]])
    X = XtX.from_array(A)[:, cols]
    b = np.array(b)
    same(X @ b, A[:, 1])
    same(X @ np.column_stack((b, -b)), np.column_stack((A[:, 1], -A[:, 1])))


def test_omitted_nonfinite_values_and_strided_coefficients():
    A = np.array([[1., np.nan, 3.], [-2., np.inf, 0.], [4., -np.inf, -1.]], order="F")
    cols = [2, 0, 2]
    X = XtX.from_array(A)[:, cols]
    B = np.arange(18.).reshape(3, 6)[::-1, ::2]
    same(X @ B, A[:, cols] @ B)
    same(X @ B[:, :1], A[:, cols] @ B[:, :1])


def test_selected_implicit_zeros_nonfinite_scales_and_coefficients():
    codes = np.array([0, 1, 2, 0, 1, 2])
    D = XtX.from_blocks([dict(names=list("abc"), codes=codes)], n=len(codes))
    cols = [2, 0, 2]
    scales = np.array([1., -1., 2., np.inf, np.nan, -np.inf])
    B = np.array([[2., np.inf, 0.], [1., 0., np.nan], [3., 1., 1.]])
    with np.errstate(invalid="ignore"):
        A = np.eye(3)[codes][:, cols] * scales[:, None]
        expected = np.sum(A[:, :, None] * B[None, :, :], axis=1)
        for X in (D, 2 * D - D):
            S = scales * X[:, cols]
            same(S @ B, expected)
            same(S @ B[:, 0], expected[:, 0])


@pytest.mark.parametrize("n,cols", [(3, []), (0, [2, 0]), (3, [1, 1])])
def test_selected_prediction_shapes(n, cols):
    S = XtX.from_array(np.zeros((n, 3)))[:, cols]
    k = len(cols)
    same(S @ np.ones(k), np.zeros(n))
    for width in (0, 1, 3):
        same(S @ np.ones((k, width)), np.zeros((n, width)))
    with pytest.raises(ValueError, match="columns"):
        S @ np.ones(3)


def test_exceptional_projection_follows_selected_order():
    # Two large finite terms overflow together before meeting infinity.
    # A scale forces the general reader, which lists rows in parent order.
    M = np.finfo(float).max
    X = XtX.from_array(np.array([[-M, np.inf, -M], [-1., 2., 5.]]))
    for D in (X, np.ones(2) * X):
        same(D[:, [0, 2, 1]] @ np.ones(3), np.array([np.nan, 6.]))
