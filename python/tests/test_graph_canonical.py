"""NumPy spellings of diagonal-only demands on an XtX Gram."""
import numpy as np
import pytest

import XtX


@pytest.mark.parametrize("extract", [
    lambda g: np.diag(g, 0),
    lambda g: np.diag(v=g, k=0),
    lambda g: np.diagonal(g, 0, axis1=0, axis2=1),
    lambda g: np.diagonal(a=g, offset=0),
    lambda g: g.diagonal(),
    lambda g: g.diagonal(0, 0, 1),
])
def test_default_gram_diagonal(extract):
    x = np.asfortranarray(np.random.default_rng(120).normal(size=(71, 8)))
    d = XtX.from_array(x)
    with XtX.design_fuse() as f:
        g = d.T @ d
        z = extract(g)
        stages, steps = f._plan(f._state(z))
        assert stages[g.number] == -1
        assert steps[0][0] == "diagonal"
        got = f.compute(z)
        assert not got.flags.writeable
        np.testing.assert_allclose(got, (x.T @ x).diagonal())


@pytest.mark.parametrize("trace", [
    np.trace, lambda g: np.trace(a=g, axis1=0, axis2=1, offset=0),
    lambda g: g.trace(), lambda g: g.trace(0, dtype=None),
])
def test_default_gram_trace(trace):
    rng = np.random.default_rng(16)
    x = np.asfortranarray(rng.normal(size=(601, 7)))
    d = XtX.from_array(x)
    w = rng.normal(size=len(x))
    expected = x.T @ (w[:, None]*x)
    with XtX.design_fuse() as f:
        g = d.crossprod(weights=w)
        z = trace(g)
        stages, _ = f._plan(f._state(z))
        assert stages[g.number] == -1
        assert isinstance(f.compute(z), np.float64)
        np.testing.assert_allclose(f.compute(z), np.trace(expected))
        np.testing.assert_allclose(f.compute(g), expected)


def test_diagonal_other_consumers_and_host_options():
    x = np.asfortranarray(np.arange(60.).reshape(20, 3))
    d = XtX.from_array(x)
    a = x.T @ x
    with XtX.design_fuse() as f:
        g = np.dot(d.T, d)
        f.output(full=g, tr=g.trace(), dia=g.diagonal(), off=np.diagonal(g, 1), cast=np.trace(g, dtype=np.float32))
    np.testing.assert_array_equal(f["full"], a)
    np.testing.assert_array_equal(f["dia"], np.diag(a))
    np.testing.assert_array_equal(f["off"], np.diag(a, 1))
    assert f["tr"] == a.trace()
    assert isinstance(f["cast"], np.float32)
    with XtX.design_fuse() as f:
        g = d.T @ d
        full = f.compute(g)
        full[0, 0] = -1
        assert g.trace() == np.trace(full)
        assert g.trace(offset=1) == np.trace(full, 1)
        np.testing.assert_array_equal(g.diagonal(-1), full.diagonal(-1))
    with XtX.design_fuse() as f:
        y = f.input(np.arange(3.))
        f.output(square=np.diag(y))
    np.testing.assert_array_equal(f["square"], np.diag(np.arange(3.)))
