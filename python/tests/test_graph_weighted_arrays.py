"""Ordinary dense row expressions and view-sensitive broadcasting."""
import numpy as np
import pytest
from scipy.special import expit

import XtX
from XtX import _core


def fixture(shape, order="C"):
    rng = np.random.default_rng(18)
    n, p = shape
    return (np.array(rng.normal(size=shape), order=order), rng.normal(size=p)/p**.5,
            rng.integers(0, 2, size=n).astype(float))


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (8, 1), (103, 7)])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("view", ["slice", "method", "numpy"])
def test_plain_rows(shape, order, view, monkeypatch):
    x, b, y = fixture(shape, order)
    original = _core.tile_expr
    seen = []

    def spy(*args):
        z = original(*args)
        seen.append(z is not None and args[0] is x)
        return z

    monkeypatch.setattr(_core, "tile_expr", spy)
    with XtX.design_fuse() as out:
        a = out.input(x)
        eta = (a @ b[:, None]).reshape(-1) if view == "method" else a @ b
        mu = expit(eta)
        w = mu * (1-mu)
        wx = {"slice": lambda: w[:, None] * a, "method": lambda: w.reshape(-1, 1) * a,
              "numpy": lambda: a * np.reshape(w, (-1, 1))}[view]()
        h = a.T @ wx
        out.output(mu=mu, g=a.T @ (y-mu), H=h, diag=np.diag(h), loss=np.sum(np.log1p(np.exp(eta))-y*eta))
        _, steps = out._plan(out._state(out.outputs))
        assert steps[0][0] == "rows"
    assert seen == [True]
    eta = x @ b
    mu = expit(eta)
    h = x.T @ ((mu * (1-mu))[:, None] * x)
    expected = dict(mu=mu, g=x.T @ (y-mu), H=h, diag=np.diag(h), loss=np.sum(np.log1p(np.exp(eta))-y*eta))
    for key, v in expected.items():
        assert out[key].shape == v.shape
        np.testing.assert_allclose(out[key], v, atol=1e-12)


def test_plain_weighted_broadcast():
    x,b,y = fixture((4,4))
    with XtX.design_fuse() as out:
        a = out.input(x)
        w = a @ b
        out.output(g=a.T @ (y-w), H=a.T @ (w*a))
    np.testing.assert_allclose(out["H"], x.T @ ((x@b) * x))
    with XtX.design_fuse() as out:
        a = out.input(x)
        w = (a @ b)[:, None]
        h = a.T @ (w*a)
        # An already returned column can now be a vector.
        out.compute(w).resize((4,), refcheck=False)
        out.output(g=a.T @ (y-(a@b)), H=h)
    np.testing.assert_allclose(out["H"], x.T @ ((x@b) * x))


@pytest.mark.parametrize("cause", ["nan", "extreme", "under", "keep", "decline"])
def test_plain_weighted_replay(cause, monkeypatch):
    x,b,y = fixture((17,4))
    if cause == "nan":
        x[1,0] = np.nan
    if cause == "extreme":
        x[0,0] = 1e-180
    if cause == "decline":
        monkeypatch.setattr(_core, "tile_expr", lambda *args: None)
    with np.errstate(under="raise" if cause == "under" else "ignore"), XtX.design_fuse() as out:
        a = out.input(x)
        mu = expit(a @ b)
        wx = (mu*(1-mu))[:, None] * a
        if cause == "keep":
            out.output(wx=wx)
        out.output(g=a.T @ (y-mu), H=a.T @ wx)
    mu = expit(x @ b)
    wx = (mu*(1-mu))[:, None] * x
    if cause == "keep":
        np.testing.assert_array_equal(out["wx"], wx)
    np.testing.assert_allclose(out["g"], x.T @ (y-mu), atol=1e-12)
    np.testing.assert_allclose(out["H"], x.T @ wx, atol=1e-12)


def test_plain_rows_preserve_errors():
    x,b,y = fixture((13,3))
    with pytest.raises(ValueError), XtX.design_fuse() as out:
        a = out.input(x)
        m = expit(a@b)
        out.output(g=a.T@(y-m), H=a.T@(m*a))
    with pytest.raises(AttributeError), XtX.design_fuse() as out:
        a = out.input(x)
        out.output(g=a.T@(y-(a@b).values))


def test_plain_rows_gradient_and_column_response():
    x,b,y = fixture((103,8))
    with XtX.design_fuse() as out:
        a = out.input(x)
        m = expit(a @ b[:,None])
        out.output(g=a.T @ (y[:,None]-m))
    np.testing.assert_allclose(out["g"], x.T @ (y[:,None]-expit(x@b[:,None])))
    assert out["g"].shape == (8,1)


def test_plain_rows_preserve_outer_broadcast():
    x,b,y = fixture((23,5))
    with XtX.design_fuse() as out:
        a = out.input(x)
        m = expit(a @ b[:,None])
        out.output(g=a.T @ (y-m), H=a.T @ (m*a))
    np.testing.assert_allclose(out["g"], x.T @ (y-expit(x@b[:,None])))
    assert out["g"].shape == (5,23)


@pytest.mark.parametrize("order", ["C", "F"])
def test_late_panel_decline(order, monkeypatch):
    x, b, y = fixture((20000, 8), order)
    x[-1, -1] = 1e-180
    original = _core.tile_expr
    calls = []

    def spy(*args):
        result = original(*args)
        calls.append(result is None)
        return result

    monkeypatch.setattr(_core, "tile_expr", spy)
    with XtX.design_fuse() as out:
        a = out.input(x)
        mu = expit(a @ b)
        out.output(mu=mu, g=a.T @ (y-mu), H=a.T @ ((mu*(1-mu))[:, None]*a))
    assert calls == [True]
    mu = expit(x @ b)
    np.testing.assert_allclose(out["mu"], mu)
    np.testing.assert_allclose(out["g"], x.T @ (y-mu))
    np.testing.assert_allclose(out["H"], x.T @ ((mu*(1-mu))[:, None]*x))
