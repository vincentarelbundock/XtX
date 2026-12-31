"""Exercise identical user functions against both backends and independent dense references."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from _frames import design_matrix, duckdb
import XtX


def robust(X, y, cl):
    V = np.linalg.inv(X.T @ X)
    b = V @ (X.T @ y)
    e = y - X @ b
    h = ((X @ V) * X).sum(axis=1)
    S = XtX.design_statistic(X, "sum", by=cl, weights=e).to_numpy()
    return dict(b=b, hc1=V @ (X.T @ ((e**2)[:, None] * X)) @ V,
                hc3=V @ (X.T @ (((e / (1 - h))**2)[:, None] * X)) @ V, cr0=V @ S.T @ S @ V)


def dense_report(x, y, cl):
    v = np.linalg.inv(x.T @ x)
    b = v @ (x.T @ y)
    s = x * (y - x @ b)[:, None]
    a = s / (1 - np.diag(x @ v @ x.T))[:, None]
    g = np.stack([s[cl == k].sum(0) for k in np.unique(cl)])
    return dict(b=b, hc1=v @ s.T @ s @ v, hc3=v @ a.T @ a @ v, cr0=v @ g.T @ g @ v)


@pytest.fixture
def inputs():
    rng = np.random.default_rng(123)
    d = pd.DataFrame(dict(x=rng.normal(size=120), y=rng.normal(size=120), w=rng.uniform(.3, 2, 120),
                          f=list("abc")*40, g=list("uv")*60, cl=np.arange(120) % 7))
    with duckdb.connect() as con:
        con.execute("create table obs as select * from d")
        yield d, con


def pair(inputs, formula):
    d, con = inputs
    a = design_matrix(formula, d)
    b = design_matrix(formula, con, table="obs")
    return ((a, *[d[k].to_numpy() for k in ("y", "w", "cl")]),
            (b, *[b.column(k) for k in ("y", "w", "cl")]))


def check(got, expected):
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("formula", ["~x", "~x+f", "~x+f+g", "~x*f", "~0+f+x", "~f/x", "~x+I(2*x)"])
def test_sources(inputs, formula):
    mem, db = pair(inputs, formula)
    x, y, w, cl = mem
    a = np.asarray(x)
    for X, Y, W, C in (mem, db):
        check(X.T @ (W[:, None] * X), a.T @ (w[:, None]*a))
        check(X.T @ Y, a.T @ y)
        if np.linalg.matrix_rank(a) == a.shape[1]:
            check(XtX.qr(X).coef(Y), np.linalg.lstsq(a, y, rcond=None)[0])


cases = {
    "square": lambda X, y, w, cl: (X**2).sum(axis=0),
    "product": lambda X, y, w, cl: (X * X).sum(axis=0),
    "absolute": lambda X, y, w, cl: np.abs(X).sum(axis=0),
    "add": lambda X, y, w, cl: (X + 1).sum(axis=0),
    "subtract": lambda X, y, w, cl: (X - 1).sum(axis=0),
    "compare": lambda X, y, w, cl: (X > 0).sum(axis=0),
    "predict": lambda X, y, w, cl: ((X @ np.linalg.inv(X.T @ X)) * X).sum(axis=1).sum(),
    "multiply": lambda X, y, w, cl: (X*w[:, None]).sum(axis=0),
    "divide": lambda X, y, w, cl: (X/w[:, None]).sum(axis=0),
    "column": lambda X, y, w, cl: X[:, 1].sum(axis=0),
    "stack": lambda X, y, w, cl: np.column_stack([X, y]).sum(axis=0),
    "logit": lambda X, y, w, cl: X.T @ expit(X @ np.ones(X.shape[1])),
}
known = {"memory": set(), "remote": set()}


@pytest.mark.parametrize("key", cases)
def test_operations(inputs, key):
    mem, db = pair(inputs, "~x+f")
    f = cases[key]
    expected = f(np.asarray(mem[0]), *mem[1:])
    if key == "column":  # XtX retains a column axis even for scalar selectors.
        expected = np.atleast_1d(expected)
    for source, args in zip(("memory", "remote"), (mem, db)):
        if key in known[source]:
            with pytest.raises((ValueError, TypeError, NotImplementedError)):
                f(*args)
        else:
            check(f(*args), expected)


def test_report(inputs):
    mem, db = pair(inputs, "~x+f")
    x, y, _, cl = mem
    ref = dense_report(np.asarray(x), y, cl)
    for X, Y, _, C in (mem, db):
        if "predict" in known["memory"]:
            with pytest.raises(ValueError):
                robust(X, Y, C)
        else:
            got = robust(X, Y, C)
            for k in ref:
                check(got[k], ref[k])


def test_row_order(inputs):
    mem, db = pair(inputs, "~x")
    check(np.asarray(mem[0][:3]), np.asarray(mem[0])[:3])
    with pytest.raises(NotImplementedError, match="position"):
        db[0][:3]


def test_column_grouping(inputs):
    mem, db = pair(inputs, "~x+f")
    for X, y, w, cl in (mem, db):
        g = XtX.design_groups(X, cl)
        check(g.T @ y, np.bincount(mem[3], weights=mem[1]))
