"""Row expressions feed two weighted products and an optional scalar."""
import numpy as np
import pytest
from scipy.special import expit

import XtX

LABEL = "tiled row expressions"


def step(d, y, b, *, explicit=False, keep=False):
    with XtX.design_fuse() as out:
        eta = d @ b
        p = expit(eta)
        w = p * (1 - p)
        z = eta + (y - p) / w
        A = d.crossprod(weights=w) if explicit else d.T @ (w * d)
        B = d.T @ (w * z)
        loss = np.sum(np.log1p(np.exp(eta)) - eta * y)
        targets = dict(A=A, B=B, loss=loss, coef=np.linalg.solve(A, B))
        if keep:
            targets["p"] = p
        preview = out.explain(targets, details=True)
        report = out.explain(targets, analyze=True)
        repeat = out.explain(targets, analyze=True)
        out.output(**targets)
    assert LABEL not in repeat["optimizations"]
    assert LABEL in preview["optimizations"]
    assert LABEL in report["optimizations"]
    return out


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("structured", [False, True])
def test_weighted_graph(matrix, explicit, structured):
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
    with XtX.design_fuse() as out:
        eta = d @ np.array([1., .5])
        v = np.expm1(np.log1p(np.abs(eta)))
        out.output(a=d.T @ (w * d), b=d.T @ (w * v), total=v.sum())
        assert LABEL in out.explain(out.outputs, analyze=True)["optimizations"]
    np.testing.assert_allclose(out["a"], d.crossprod(weights=w), atol=1e-10)
    np.testing.assert_allclose(out["b"], d.T @ (w * np.abs(x + .5)), atol=1e-10)
    np.testing.assert_allclose(out["total"], np.abs(x + .5).sum())


def test_unsupported_and_error_paths():
    x = np.arange(8.)
    d = XtX.from_array(np.column_stack([x, np.ones_like(x)]))
    with XtX.design_fuse() as out:
        eta = d @ np.ones(2)
        w = np.sin(eta)
        out.output(a=d.crossprod(weights=w), b=d.T @ (w * x))
        assert LABEL not in out.explain(out.outputs, analyze=True)["optimizations"]
    np.testing.assert_allclose(out["b"], d.T @ (np.sin(x + 1) * x))
    with pytest.raises(ValueError, match="operand"):
        with XtX.design_fuse() as out:
            eta = d @ np.ones(3)
            out.output(a=d.crossprod(weights=eta), b=d.T @ (eta * x))
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError):
        with XtX.design_fuse() as out:
            eta = d @ np.zeros(2)
            out.output(a=d.crossprod(weights=eta), b=d.T @ (1 / eta))


def test_underflow_and_extreme_logits():
    x = np.array([-1000., 0., 1000.])
    d = XtX.from_array(x[:, None])
    with XtX.design_fuse() as out:
        eta = d @ np.ones(1)
        w = expit(eta)
        out.output(a=d.crossprod(weights=w), b=d.T @ (w * x), total=w.sum())
        assert LABEL in out.explain(out.outputs, analyze=True)["optimizations"]
    np.testing.assert_equal(out["total"], 1.5)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        with XtX.design_fuse() as out:
            w = np.exp(-np.abs(d @ np.ones(1)))
            out.output(a=d.crossprod(weights=w), b=d.T @ (w * x))


def test_preserve_broadcast():
    x = np.arange(8.)
    d = XtX.from_array(x[:, None])
    with XtX.design_fuse() as out:
        w = d @ np.ones(1)
        out.output(a=d.crossprod(weights=w), b=d.T @ (w * x[:, None]))
        assert LABEL not in out.explain(out.outputs, analyze=True)["optimizations"]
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
    with XtX.design_fuse() as out:
        eta = d @ beta
        t = np.exp(-abs(eta))
        inv = 1. / (1. + t)
        negative = eta < 0
        base = (1. - negative) - y
        value = np.log1p(t) + base * eta
        slope = base - (1. - 2. * negative) * t * inv
        out.output(gradient=d.T @ slope, value=value.sum())
        if hessian:
            out.output(hessian=d.crossprod(weights=t * inv * inv))
        assert LABEL in out.explain(out.outputs, analyze=True)["optimizations"]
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
        assert args[-3] == -1  # no Hessian root
        result = run(*args)
        assert result[0] is None
        calls.append(True)
        return result

    monkeypatch.setattr(_core, "tile_expr", check)
    with XtX.design_fuse() as out:
        eta = d @ beta
        out.output(gradient=d.T @ np.sign(eta))
        if loss:
            out.output(value=np.abs(eta).sum())
    assert calls == [True]
    np.testing.assert_allclose(out["gradient"], x.T @ np.sign(x @ beta), atol=1e-12)
    if loss:
        np.testing.assert_allclose(out["value"], np.abs(x @ beta).sum())


def test_boolean_semantics():
    x = np.arange(-3., 4.)[:, None]
    d = XtX.from_array(x)
    with XtX.design_fuse() as out:
        mask = (d @ np.ones(1)) < 0.
        out.output(gradient=d.T @ (mask + mask), count=mask.sum())
        assert LABEL not in out.explain(out.outputs, analyze=True)["optimizations"]
    assert isinstance(out["count"], np.integer)
    np.testing.assert_equal(out["gradient"], [-6.])


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("bad", [False, True])
def test_multiple_registers(threads, bad):
    n = 70007
    x = np.linspace(-1., 1., n)
    y = np.cos(x)[::-1]
    if bad:
        y[-1] = np.nan
    X = np.column_stack([np.ones(n), x]).copy(order="F")
    d = XtX.from_array(X)
    b = np.array([.5, -.25])
    old = XtX.options(threads=threads)
    try:
        with XtX.design_fuse() as out:
            eta = d @ b
            mu = expit(eta)
            w = mu*(1-mu)
            targets = dict(eta=eta, mu=mu, w=w, information=d.crossprod(weights=w),
                           score=d.T @ (y-mu), loss=np.sum(eta*y))
            assert LABEL in out.explain(targets, details=True)["optimizations"]
            assert (LABEL in out.explain(targets, analyze=True)["optimizations"]) == (not bad)
            out.output(**targets)
    finally:
        XtX.options(**old)
    eta = X @ b
    mu = expit(eta)
    w = mu*(1-mu)
    ref = dict(eta=eta, mu=mu, w=w, information=X.T @ (w[:, None]*X),
               score=X.T @ (y-mu), loss=np.sum(eta*y))
    for name, expected in ref.items():
        np.testing.assert_allclose(out[name], expected, atol=1e-9)
