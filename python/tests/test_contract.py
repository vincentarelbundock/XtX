"""The contraction of the core's moments with the contrasts into finished
products (core/contract.c), against the dense matrix."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX import _ops

FORMULAS = [
    "y ~ x + z",
    "y ~ g",
    "y ~ 0 + g",
    "y ~ x * g + h",
    "y ~ x * z * g",
    "y ~ g:h:k + x",
    "y ~ poly(x, 3) * g + z:h",
    "y ~ g * h * k + poly(z, 2):g",
    "y ~ C(g, contr.sum) * h",
    "y ~ C(g, contr.helmert) + C(h, contr.sum):x",
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 3000
    return pd.DataFrame(
        dict(
            y=rng.normal(size=n),
            x=rng.normal(size=n),
            z=rng.uniform(size=n),
            g=pd.Categorical(rng.choice(list("abcdef"), n)),
            h=rng.choice(list("XYZW"), n),
            k=rng.choice(list("uvw"), n),
        )
    )


def close(a, b, tol=1e-11):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.max(np.abs(a - b) / (1 + np.abs(b)), initial=0) < tol


@pytest.mark.parametrize("formula", FORMULAS)
def test_contracted_products_match_dense(data, formula):
    D = design_matrix(formula, data)
    assert D.structured
    X = np.asarray(D)
    n, p = X.shape
    rng = np.random.default_rng(3)
    Y1 = rng.normal(size=(n, 1))
    Y3 = np.asfortranarray(rng.normal(size=(n, 3)))
    B = np.asfortranarray(rng.normal(size=(p, 2)))
    V = rng.normal(size=(p, p))
    w = rng.uniform(0.5, 2, n)
    grp = rng.integers(1, 8, n).astype(np.int32)
    assert close(_ops.xty(D, Y1), X.T @ Y1)
    assert close(_ops.xty(D, Y3), X.T @ Y3)
    assert close(_ops.xty(D, None), X.sum(axis=0)[:, None])
    assert close(_ops.mult(D, B), X @ B)
    assert close(_ops.mult(D, B[:, :1]), X @ B[:, :1])
    assert close(_ops.quad(D, V), np.sum((X @ V) * X, axis=1))
    for ww in (None, w):
        Xw = X if ww is None else X * ww[:, None]
        expected = np.vstack([Xw[grp == g].sum(axis=0) for g in range(1, 8)])
        assert close(XtX.design_statistic(D, "sum", by=grp, weights=ww).values, expected)


def test_quad_over_the_cap_is_none(data, monkeypatch):
    D = design_matrix("y ~ g * h + x", data)
    V = np.eye(D.p)
    monkeypatch.setattr(_ops, "QUAD_CAP", -1)
    assert _ops.quad(D, V) is None


def test_contracted_products_threads(data):
    D = design_matrix("y ~ g * h * x", data)
    Y = np.asfortranarray(np.random.default_rng(1).normal(size=(D.n, 2)))
    old = XtX.options()["threads"]
    try:
        XtX.options(threads=2)
        a = _ops.xty(D, Y)
        b = _ops.xty(D, Y)
    finally:
        XtX.options(threads=old)
    assert np.array_equal(a.view(np.int64), b.view(np.int64))
