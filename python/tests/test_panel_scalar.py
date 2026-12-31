"""A scalar input may be broadcast inside a response but its sum is still scalar."""

import numpy as np
import pytest

import XtX


@pytest.mark.parametrize("value", [2.0, np.float64(2.0), np.array(2.0)])
def test_panel_scalar_sum(value):
    x = np.asfortranarray(np.arange(12.).reshape(6, 2))
    d = XtX.from_array(x)
    with XtX.design_fuse() as out:
        s = out.input(value)
        out.output(c=d.T @ (np.ones(6) * s), g=d.sum(axis=0), t=np.sum(s))
    np.testing.assert_array_equal(out["c"], x.T @ np.full(6, value))
    np.testing.assert_array_equal(out["g"], x.sum(axis=0))
    assert out["t"] == np.sum(value)
