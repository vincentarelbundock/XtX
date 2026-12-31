"""Planner guarantees for public diagonal projections."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _plan
from XtX._graph import _Node
from _frames import design_matrix
from _graph_checks import assert_float_behavior


@pytest.mark.parametrize("kind", ["factor", "difference", "scaled", "ordered", "subset"])
def test_public_prediction_projection(kind):
    rng = np.random.default_rng(10)
    data = pd.DataFrame(dict(x=rng.normal(size=120), g=list("abcdefghijklmnopqrst") * 6))
    d = design_matrix("~x*g", data).__wrapped__
    if kind == "difference":
        d = design_matrix("~x*g", data.iloc[::-1].reset_index(drop=True)).__wrapped__ - d
    elif kind == "scaled":
        d = d * rng.normal(size=d.n)
    elif kind == "ordered":
        d = d[:, [0, 2, 3]]
    elif kind == "subset":
        d = d[:, [2, 1, 2]]
    a = np.asarray(d)
    b = rng.normal(size=d.p)
    v = rng.normal(size=(d.p, d.p))
    v = v + v.T
    expected = ((a @ v) * a).sum(axis=1)
    kernel = "contract_predict" if kind == "factor" else "rows_predict"
    with patch.object(_plan._core, kernel, wraps=getattr(_plan._core, kernel)) as quad:
        with XtX.design_fuse() as f:
            q = np.diag(d @ v @ d.T)
            assert "stream" in dict(f._plan(f._state(q))[1])
            np.testing.assert_allclose(f.compute(q), expected, atol=1e-12)
        assert quad.called == (kind != "subset")
    with patch.object(_plan._core, kernel, wraps=getattr(_plan._core, kernel)) as joint:
        with XtX.design_fuse() as f:
            z = d @ v @ d.T
            out = [np.diag(z.T), d @ b]
            if kind != "subset":
                assert "predict" in dict(f._plan(f._state(out))[1])
            q, fit = f.compute(out)
            assert not q.flags.writeable
            np.testing.assert_allclose(q, expected, atol=1e-12)
            np.testing.assert_allclose(fit, a @ b, atol=1e-12)
        if kind != "subset":
            assert joint.called


@pytest.mark.parametrize("extract", [np.diag, np.trace])
@pytest.mark.parametrize("err,value", [("over", 1e200), ("under", 1e-200), ("invalid", np.inf)])
def test_design_gram_signals(extract, err, value):
    a = np.full((4, 3), value)
    a[0, 0] = 0
    d = XtX.from_array(a)

    def fused():
        with XtX.design_fuse() as f:
            return f.compute(extract(d.T @ d))

    with np.errstate(**{err: "raise"}):
        assert_float_behavior(lambda: extract(d.T @ d), fused)


def test_product_shape_reads_each_operand_once(monkeypatch):
    calls = []
    shape = _Node.shape.fget
    def count(x):
        calls.append(x.number)
        return shape(x)
    monkeypatch.setattr(_Node, "shape", property(count))
    with XtX.design_fuse() as f:
        x = f.input(np.eye(2))
        for _ in range(8):
            x = x @ np.eye(2)
        assert x.shape == (2, 2)
    assert len(calls) == 9


@pytest.mark.parametrize("symmetric", [False, True])
def test_sparse_projection_preserves_cancellation(symmetric):
    # Combining opposite coefficients first returns 1 even for symmetric V.
    d = design_matrix("~x*g", pd.DataFrame(dict(x=np.ones(60), g=list("abcdefghijklmnopqrst")*3))).__wrapped__
    v = np.zeros((d.p, d.p))
    v[:2, :2] = [[1., -1e16], [-1e16, 2e16]] if symmetric else [[1., 1e16], [-1e16, 0.]]
    expected = np.diag(d @ v @ d.T)
    np.testing.assert_array_equal(expected, 0.)
    for paired in (True, False):
        with XtX.design_fuse() as f:
            q = np.diag(d @ v @ d.T)
            out = [q, d @ np.ones(d.p)] if paired else [q]
            np.testing.assert_array_equal(f.compute(out)[0], expected)


def test_deferred_variance():
    d = design_matrix("~g", pd.DataFrame(dict(g=list("abcde") * 5))).__wrapped__
    b = np.ones(d.p)
    g = d.T @ d
    v = np.linalg.inv(g)
    with XtX.design_fuse() as f:
        m = np.linalg.inv(f.input(g))
        out = [d @ b, np.diag(d @ m @ d.T)]
        assert "predict" in dict(f._plan(f._state(out))[1])
        fit, q = f.compute(out)
    np.testing.assert_allclose(q, np.diag(d @ v @ d.T))
    np.testing.assert_allclose(fit, d @ b)


@pytest.mark.parametrize("kind", ["difference", "inline", "scaled", "input", "sum", "nested"])
def test_deferred_design_projection(kind, monkeypatch):
    data = pd.DataFrame(dict(x=np.arange(60.), g=list("abc") * 20))
    d = design_matrix("~x*g", data).__wrapped__
    d1 = design_matrix("~x*g", data.iloc[::-1].reset_index(drop=True)).__wrapped__
    delta = d1 - d
    s = np.linspace(1, 2, d.n)[:, None]
    v = np.random.default_rng(67).normal(size=(d.p, d.p))
    x = np.asarray(delta)
    if kind == "sum":
        x = np.asarray(d1) + np.asarray(d)
    elif kind == "scaled":
        x = s * np.asarray(d)
    elif kind == "nested":
        x = s * x
    expected = ((x @ v) * x).sum(axis=1)
    run = _Node.run

    executed = []

    def guard(node):
        executed.append(node.number)
        return run(node)

    with XtX.design_fuse() as f:
        if kind == "inline":
            z = (d1 - d) @ v @ (d1 - d).T
        else:
            if kind == "input":
                e = f.input(delta)
            elif kind == "sum":
                e = d1 + d
            elif kind == "scaled":
                e = s * d
            elif kind == "nested":
                e = (d1 - d) * s
            else:
                e = d1 - d
            z = e @ v @ e.T
        monkeypatch.setattr(_Node, "run", guard)
        f.output(q=np.diag(z))
    assert z.number not in executed, "formed full covariance"
    np.testing.assert_allclose(f["q"], expected, atol=1e-10)
