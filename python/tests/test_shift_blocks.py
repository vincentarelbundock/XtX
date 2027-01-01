"""QR shifts require a representable change of basis on the actual columns."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb

import XtX
from XtX import _qr, _qr_remote


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("power", [-500, -540])
def test_representability_of_joint_shift(power):
    # Each shift is 2s. Its product with the other shift can vanish
    # even when every entry of the original and shifted designs is finite.
    a = np.tile([1., -1.], 4) * 2.**500
    s = 2.**power
    x = np.tile([1., 1., 3., 3.], 2) * s
    z = np.repeat([1., 3.], 4) * s
    D = design_matrix("~ a + a:x + a:z + a:x:z", pd.DataFrame(dict(a=a, x=x, z=z)))
    moved = _qr._centering(D)
    if power == -540:
        assert moved is None
    else:
        T, shifted = moved
        assert T[1, 4] == 2.**-998
        np.testing.assert_array_equal(np.asarray(shifted)[:, 4], a * (x - 2*s) * (z - 2*s))


def _observations():
    i = np.tile([0, 1], 4)
    u = np.repeat([-3., -1., 1., 3.], 2)
    d = pd.DataFrame(dict(f=np.array(["A", "B"])[i], x=2.**16 + u,
                          y=np.array([3., -5.])[i] + np.array([2., -3.])[i] * u))
    return d, i


def _check(D, y, *, remote=False):
    mu = 2.**16
    expected = np.eye(4)
    expected[0, 2] = expected[1, 3] = -mu
    T, shifted = _qr_remote.centering(D) if remote else _qr._centering(D)
    np.testing.assert_array_equal(T, expected)
    np.testing.assert_array_equal(shifted.T @ shifted, np.diag([4., 4., 20., 20.]))
    fit = XtX.qr(D)
    assert fit.rank == 4
    np.testing.assert_allclose(fit.coef(y), [3 - 2*mu, -5 + 3*mu, 2, -3],
                               rtol=np.sqrt(np.finfo(float).eps), atol=0)


def test_indicators_without_global_intercept():
    d, codes = _observations()
    _check(design_matrix("~ 0 + f + f:x", d), d.y.to_numpy())
    D = XtX.from_blocks([dict(names=["A", "B"], codes=codes),
                         dict(names=["Ax", "Bx"], codes=codes, values=[d.x.to_numpy()])], n=len(d))
    _check(D, d.y.to_numpy())
    assert _qr._centering(design_matrix("~ 0 + f:x", d)) is None


def test_remote_indicators_without_global_intercept():
    d, _ = _observations()
    with duckdb.connect(config={"threads": 1}) as con:
        con.register("observations", d)
        _check(design_matrix("~ 0 + f + f:x", con, table="observations"), "y", remote=True)
