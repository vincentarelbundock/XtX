"""Quadratic forms keep each selected position through cancellation."""

import numpy as np
import XtX


def test_repeated_quadratic_columns():
    old = XtX.options(threads=1)
    try:
        x = np.array([3., -3., 6.])
        z = np.array([2., 1., -2.])
        D = XtX.from_array(np.column_stack((x, z)))

        # Column sums are 1, -1, 1. Summing the coefficients first in
        # binary64 loses the first unit, so a repeated x gives 0 instead of x².
        h = 2.**53
        V = np.array([[h, 1., -h], [h, -1., -h], [1., 0., 0.]]).T
        np.testing.assert_array_equal(XtX.quadratic_diagonal(D[:, [0, 0, 0]], V), x*x)

        # The two copies of x cancel in the first projection, leaving z.
        # The other projections are zero, so the quadratic form is x*z.
        V = np.zeros((3, 3))
        V[:, 0] = [2.**60, 1., -2.**60]
        np.testing.assert_array_equal(XtX.quadratic_diagonal(D[:, [0, 1, 0]], V), x*z)
    finally:
        XtX.options(**old)
