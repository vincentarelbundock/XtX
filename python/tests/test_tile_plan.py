"""Row expressions feed two weighted products and an optional scalar."""
import numpy as np
import pytest
from scipy.special import expit

import XtX

def normal_equations(X, b, y):
    eta = X @ b
    p = expit(eta)
    w = p * (1 - p)
    z = eta + (y - p) / w
    return dict(A=X.T @ (w[:, None] * X), B=X.T @ (w * z), loss=np.sum(np.log1p(np.exp(eta)) - eta * y))


def step(d, y, b, *, explicit=False, keep=False):
    if not keep:
        out = XtX.design_prepare(normal_equations, d, fixed={"y": y.ravel()})(b=b.ravel())
        if b.ndim == 2:
            out["B"] = out["B"][:, None]
        out["coef"] = np.linalg.solve(out["A"], out["B"])
        return out
    eta = d @ b
    p = expit(eta)
    w = p * (1 - p)
    z = eta + (y - p) / w
    A = d.crossprod(weights=w.ravel()) if explicit else d.T @ (w.reshape(-1, 1) * d)
    B = d.T @ (w * z)
    loss = np.sum(np.log1p(np.exp(eta)) - eta * y)
    return dict(A=A, B=B, loss=loss, coef=np.linalg.solve(A, B), p=p)


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("structured", [False, True])
def test_weighted_fit(matrix, explicit, structured):
    rng = np.random.default_rng(82)
    x = rng.normal(size=8000)
    if structured:
        pytest.importorskip("formulaic")
        pytest.importorskip("pandas")
        from _frames import design_matrix
        import pandas as pd

        d = design_matrix("~ x + f", pd.DataFrame({"x": x, "f": np.where(x > 0, "a", "b")}))
        X = np.asarray(d)
    else:
        X = np.column_stack([np.ones(len(x)), x, x ** 2])
        d = XtX.from_array(X)
    y = (rng.random(len(x)) > .5).astype(float)
    b = rng.normal(size=X.shape[1]) / 3
    if matrix:
        b, y = b[:, None], y[:, None]
    out = step(d, y, b, explicit=explicit)
    plain = step(d, y, b, explicit=explicit, keep=True)
    for name, value in out.items():
        assert np.shape(value) == np.shape(plain[name])
        np.testing.assert_allclose(value, plain[name], rtol=1e-10, atol=1e-9)
    eta = X @ b
    p = expit(eta)
    w = p * (1 - p)
    np.testing.assert_allclose(plain["p"], p)
    np.testing.assert_allclose(plain["A"], X.T @ (w.reshape(-1, 1) * X), rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(plain["B"], X.T @ (w * eta + (y - p)), rtol=1e-10, atol=1e-9)


def test_direct_and_unary():
    x = np.linspace(-4, 4, 200)
    d = XtX.from_array(np.column_stack([x, np.ones_like(x)]))
    w = x ** 2 - 2
    eta = d @ np.array([1., .5])
    v = np.expm1(np.log1p(np.abs(eta)))
    out = dict(a=d.T @ (w * d), b=d.T @ (w * v), total=v.sum())
    np.testing.assert_allclose(out["a"], d.crossprod(weights=w), atol=1e-10)
    np.testing.assert_allclose(out["b"], d.T @ (w * np.abs(x + .5)), atol=1e-10)
    np.testing.assert_allclose(out["total"], np.abs(x + .5).sum())


def test_unsupported_and_error_paths():
    x = np.arange(8.)
    d = XtX.from_array(np.column_stack([x, np.ones_like(x)]))
    eta = d @ np.ones(2)
    w = np.sin(eta)
    out = dict(a=d.crossprod(weights=w), b=d.T @ (w * x))
    np.testing.assert_allclose(out["b"], d.T @ (np.sin(x + 1) * x))
    with pytest.raises(ValueError, match="operand"):
        eta = d @ np.ones(3)
        out = dict(a=d.crossprod(weights=eta), b=d.T @ (eta * x))
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError):
        eta = d @ np.zeros(2)
        out = dict(a=d.crossprod(weights=eta), b=d.T @ (1 / eta))


def test_underflow_and_extreme_logits():
    x = np.array([-1000., 0., 1000.])
    d = XtX.from_array(x[:, None])
    eta = d @ np.ones(1)
    w = expit(eta)
    out = dict(a=d.crossprod(weights=w), b=d.T @ (w * x), total=w.sum())
    np.testing.assert_equal(out["total"], 1.5)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        w = np.exp(-np.abs(d @ np.ones(1)))
        out = dict(a=d.crossprod(weights=w), b=d.T @ (w * x))


def test_preserve_broadcast():
    x = np.arange(8.)
    d = XtX.from_array(x[:, None])
    w = d @ np.ones(1)
    out = dict(a=d.crossprod(weights=w), b=d.T @ (w * x[:, None]))
    np.testing.assert_allclose(out["b"], d.T @ (x * x[:, None]))


@pytest.mark.parametrize("hessian", [False, True])
@pytest.mark.parametrize("matrix", [False, True])
def test_stable_logit(hessian, matrix):
    # Extreme logits exercise both branches, including exact saturation.
    a = np.array([-1000., -25., -2., 0., 2., 25., 1000.])
    x = np.column_stack((np.ones_like(a), a))
    y = np.array([0., 1., 0., 0., 1., 0., 1.])
    beta = np.array([0., 1.])
    if matrix:
        y, beta = y[:, None], beta[:, None]
    d = XtX.from_array(x)
    eta = d @ beta
    t = np.exp(-abs(eta))
    inv = 1. / (1. + t)
    negative = eta < 0
    base = (1. - negative) - y
    value = np.log1p(t) + base * eta
    slope = base - (1. - 2. * negative) * t * inv
    out = dict(gradient=d.T @ slope, value=value.sum())
    if hessian:
        out.update(hessian=d.crossprod(weights=(t * inv * inv).ravel()))
    probability = expit(x @ beta)
    expected = np.logaddexp(0., (1. - 2. * y) * (x @ beta)).sum()
    np.testing.assert_allclose(out["value"], expected)
    np.testing.assert_allclose(out["gradient"], x.T @ (probability - y), atol=1e-12)
    if hessian:
        p = probability.reshape(-1, 1)
        np.testing.assert_allclose(out["hessian"], x.T @ (p * (1. - p) * x), atol=1e-12)


@pytest.mark.parametrize("loss", [False, True])
def test_gradient_without_gram(monkeypatch, loss):
    from XtX import _core

    # A wide design needs only a predictor and the length-p gradient.
    x = np.random.default_rng(71).normal(size=(19, 4096))
    beta = x[0] / x.shape[1]
    d = XtX.from_array(x)
    run = _core.tile_expr
    calls = []

    def check(*args):
        records = args[3]
        assert np.all(records[:, 2] == -1)  # no matrix output
        result = run(*args)
        assert sorted(np.size(x) for x in result) == ([1] if loss else []) + [d.p]
        calls.append(True)
        return result

    monkeypatch.setattr(_core, "tile_expr", check)

    def objective(X, b):
        eta = X @ b
        slope = 1. * (0. < eta) - 1. * (eta < 0.)
        return dict(gradient=X.T @ slope, value=np.sum(np.abs(eta)))

    out = XtX.design_prepare(objective, d)(b=beta, outputs=None if loss else "gradient")
    assert calls == [True]
    np.testing.assert_allclose(out["gradient"], x.T @ np.sign(x @ beta), atol=1e-12)
    if loss:
        np.testing.assert_allclose(out["value"], np.abs(x @ beta).sum())


def test_boolean_semantics():
    x = np.arange(-3., 4.)[:, None]
    d = XtX.from_array(x)
    mask = (d @ np.ones(1)) < 0.
    out = dict(gradient=d.T @ (mask + mask), count=mask.sum())
    assert isinstance(out["count"], np.integer)
    np.testing.assert_equal(out["gradient"], [-6.])
