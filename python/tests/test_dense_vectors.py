"""Ordinary matrix-backed prediction and transpose products."""

from itertools import permutations

import numpy as np
import pytest

import XtX


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("n, p, layout", [
    (0, 3, "F"), (1, 1, "C"), (1025, 33, "view"),
    (65536, 5, "F"), (65537, 7, "C"),
])
def test_dense_vector_and_matrix_rhs(n, p, layout):
    rng = np.random.default_rng(518)
    X = (rng.normal(size=(n, 2 * p))[:, ::-2] if layout == "view"
         else rng.normal(size=(n, p)).copy(order=layout))
    D = XtX.from_array(X)
    for op, ref, size in ((D, X, p), (D.T, X.T, n)):
        # The same noncontiguous vector as a vector and as a single column.
        rhs = rng.normal(size=(size, 3))[::-1]
        for y in (rhs[:, 0], rhs[:, :1], rhs):
            expected = ref @ y
            actual = op @ y
            assert actual.shape == expected.shape
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-11)


def test_dense_vectors_preserve_extreme_products_and_zero_times_inf():
    X = np.diag([2.**800, 2.**-800, 1.])
    D = XtX.from_array(X)
    v = np.array([2.**-800, 2.**800, 2.**-1074])
    for op, ref in ((D, X), (D.T, X.T)):
        np.testing.assert_array_equal(op @ v, ref @ v)
        with np.errstate(invalid="ignore"):
            u = np.array([np.inf, 1., 1.])
            np.testing.assert_array_equal(op @ u, ref @ u)


def test_dense_products_use_design_shape_while_sharing_values():
    a = np.ones((6, 1))
    D = XtX.from_array(a)
    a.resize((2, 3, 1))
    a[0, 0, 0] = 2.
    np.testing.assert_array_equal(D @ [1.], [2., 1., 1., 1., 1., 1.])
    np.testing.assert_array_equal(D.T @ np.ones(6), [7.])


def test_dense_scores_keep_exact_unit_in_batch():
    X = np.array(list(permutations([2.**54, -2.**54, 1.]))).T
    D = XtX.from_array(X)
    Y = np.tile([1., -1.], (3, 1))
    expected = np.tile([1., -1.], (6, 1))
    np.testing.assert_array_equal(D.T @ Y[:, 0], expected[:, 0])
    np.testing.assert_array_equal(D.T @ Y, expected)
    np.testing.assert_array_equal(D.T @ XtX.from_array(Y), expected)
