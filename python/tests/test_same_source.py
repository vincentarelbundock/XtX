"""Exercise identical user functions against both backends and independent dense references."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, ndtr
from formulaic import model_matrix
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
    d["id"] = np.arange(len(d))
    d["first_level"] = (d.f == "a").astype(int)
    d["cl2"] = d.id % 5
    d["cell"] = d.cl * 5 + d.cl2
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
    a = np.asarray(model_matrix(formula, inputs[0]))
    check(np.asarray(x), a)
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
    "probit": lambda X, y, w, cl: X.T @ ndtr(X @ np.ones(X.shape[1])),
    "cloglog": lambda X, y, w, cl: X.T @ (1 - np.exp(-np.exp(X @ np.ones(X.shape[1])))),
    "poisson": lambda X, y, w, cl: X.T @ ((w * np.exp(X @ np.ones(X.shape[1]) + w))[:, None] * X),
    "nb": lambda X, y, w, cl: X.T @ ((w / (np.exp(-(X @ np.ones(X.shape[1]))) + .5))[:, None] * X),
    "threshold": lambda X, y, w, cl: X.T @ XtX.where(y > 0, np.maximum(w, 1), 0),
}


@pytest.mark.parametrize("key", cases)
def test_operations(inputs, key):
    mem, db = pair(inputs, "~x+f")
    f = cases[key]
    expected = f(np.asarray(mem[0]), *mem[1:])
    if key == "column":  # XtX retains a column axis even for scalar selectors.
        expected = np.atleast_1d(expected)
    for args in (mem, db):
        check(f(*args), expected)


def test_report(inputs):
    mem, db = pair(inputs, "~x+f")
    x, y, _, cl = mem
    ref = dense_report(np.asarray(x), y, cl)
    for X, Y, _, C in ((np.asarray(x), y, None, cl), mem, db):
        got = robust(X, Y, C)
        for k in ref:
            check(got[k], ref[k])


# Positional indexing assumes row order. Remote Formulaic only parses bare
# categorical columns and C(column), so store explicit contrast columns below.
unsupported = [
    ("position", lambda D, con: D[:3]),
    ("no SQL translation", lambda D, con: design_matrix("~C(f, contr.sum)", con, table="obs")),
    ("no SQL translation", lambda D, con: design_matrix("~C(f, contr.helmert)", con, table="obs")),
]


@pytest.mark.parametrize("message,operation", unsupported)
def test_unsupported(inputs, message, operation):
    mem, db = pair(inputs, "~x")
    check(np.asarray(mem[0][:3]), np.asarray(mem[0])[:3])
    with pytest.raises(NotImplementedError, match=message):
        operation(db[0], inputs[1])


def test_column_grouping(inputs):
    mem, db = pair(inputs, "~x+f")
    for X, y, w, cl in (mem, db):
        g = XtX.design_groups(X, cl)
        check(g.T @ y, np.bincount(mem[3], weights=mem[1]))

        centered = y - g @ ((g.T @ y) / g.counts)
        if X is db[0]:
            frame = centered.to_frame(keep="id").sort_values("id")
            check(frame.id.to_numpy(), inputs[0].id.to_numpy())
            centered = frame.iloc[:, 1].to_numpy()
        check(centered, (inputs[0].y - inputs[0].groupby("cl").y.transform("mean")).to_numpy())


def two_way(X, y, cl, cl2, cell):
    v = np.linalg.inv(X.T @ X)
    e = y - X @ (v @ (X.T @ y))

    def meat(k):
        scores = XtX.design_statistic(X, "sum", by=k, weights=e).to_numpy()
        return scores.T @ scores

    return v @ (meat(cl) + meat(cl2) - meat(cell)) @ v


def test_two_way(inputs):
    d, _ = inputs
    mem, db = pair(inputs, "~x+f")
    x = np.asarray(mem[0])
    keys = ["cl", "cl2", "cell"]
    # Sum reference scores independently using the original cluster labels.
    v = np.linalg.inv(x.T @ x)
    residual = d.y.to_numpy() - x @ np.linalg.lstsq(x, d.y, rcond=None)[0]
    scores = pd.DataFrame(x * residual[:, None])
    totals = [scores.groupby(k).sum().to_numpy() for k in (d.cl, d.cl2, [d.cl, d.cl2])]
    a, b, c = [s.T @ s for s in totals]
    ref = v @ (a + b - c) @ v
    for X in (x, mem[0]):
        check(two_way(X, mem[1], *(d[k].to_numpy() for k in keys)), ref)
    check(two_way(db[0], db[1], *(db[0].column(k) for k in keys)), ref)


def test_new_rows(inputs):
    d, con = inputs
    formula = "~x+f"
    train = np.asarray(model_matrix(formula, d))
    v = np.linalg.inv(train.T @ train)
    new = d.iloc[:18].copy()
    new["x"] -= .35
    con.execute("create table held_out as select * from new order by id desc")

    def variance(X):
        return ((X @ v) * X).sum(axis=1)

    x = np.asarray(model_matrix(formula, new))
    ref = np.diag(x @ v @ x.T)
    check(variance(x), ref)
    check(variance(design_matrix(formula, new)), ref)
    pred = variance(design_matrix(formula, con, table="held_out"))
    frame = pred.to_frame(keep="id").sort_values("id")
    check(frame.id.to_numpy(), new.id.to_numpy())
    check(frame.iloc[:, 1].to_numpy(), ref)


def gram(X, w):
    return X.T @ (w[:, None] * X)


@pytest.mark.parametrize("coding", ["sum", "helmert"])
def test_contrasts(inputs, coding):
    d, con = inputs
    formula = f"~x+C(f, contr.{coding})"
    w = d.w.to_numpy()
    x = np.asarray(model_matrix(formula, d))
    ref = gram(x, w)
    check(gram(design_matrix(formula, d), w), ref)
    # The same contrast matrix in stored numeric columns for DuckDB.
    coded = pd.DataFrame(x, columns=["i", "z", "f1", "f2"]).assign(w=w)
    con.execute("create table coded_obs as select * from coded")
    D = design_matrix("~0+i+z+f1+f2", con, table="coded_obs")
    check(gram(D, D.column("w")), ref)


def test_single_observed_level_and_missing_rows(inputs):
    d, con = inputs
    mem, db = pair(inputs, "~x+f")
    take = (d.f == "a").to_numpy()
    ref = gram(np.asarray(mem[0])[take], mem[2][take])
    check(gram(mem[0][take], mem[2][take]), ref)
    D = db[0].filter(db[0].column("first_level") == 1)
    check(gram(D, D.column("w")), ref)

    incomplete = d.copy()
    incomplete.loc[[1, 7], "x"] = np.nan
    con.execute("create table incomplete_obs as select * from incomplete")
    clean = incomplete.dropna()
    w = clean.w.to_numpy()
    ref = gram(np.asarray(model_matrix("~x+f", clean)), w)
    check(gram(design_matrix("~x+f", incomplete), w), ref)
    D = design_matrix("~x+f", con, table="incomplete_obs")
    check(gram(D, D.column("w")), ref)
