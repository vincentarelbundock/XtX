"""Checks shared by the in-memory graph tests."""

import numpy as np
import pytest


def assert_float_behavior(eager, fused):
    """BLAS implementations differ in which floating-point flags reach NumPy."""
    try:
        expected = eager()
    except FloatingPointError:
        with pytest.raises(FloatingPointError):
            fused()
    else:
        np.testing.assert_array_equal(fused(), expected)
