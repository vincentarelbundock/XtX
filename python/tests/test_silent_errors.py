"""Cases where a wrong line gave a wrong number, or lost a check, and no other test turned red (each names its line)."""

import gc

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX
from XtX import design_fuse, design_groups, design_statistic

M = XtX.FormulaicMaterializer


def same(a, b, **kw):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), **{"rtol": 1e-12, "atol": 1e-12, **kw})


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(11)
    n = 60
    d = pd.DataFrame({"y": r.normal(size=n), "x": r.normal(size=n), "z": r.normal(size=n), "w": r.uniform(0.5, 2, n),
                      "g": r.choice(list("abcd"), n), "h": r.choice(list("uvw"), n)})
    return d


@pytest.fixture(scope="module")
def remote(data):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("d", data)
    con.execute("CREATE TABLE t AS SELECT * FROM d")
    return model_matrix("~ x + z", con, materializer=M, materializer_params={"table": "t"}).__wrapped__


def test_products_read_the_array_of_the_caller_again():  # _algebra.py:56, 86
    X = np.asfortranarray(np.random.default_rng(1).normal(size=(12, 3)))
    other = XtX.from_array(np.arange(24.0).reshape(12, 2))
    D = XtX.from_array(X)
    J = D - XtX.from_array(np.zeros((12, 3)))
    w = np.linspace(1, 2, 12)
    before = D.crossprod(other), (w * J) @ np.ones(3)
    X *= 1e250
    ref = np.array(X)
    same(D.crossprod(other), ref.T @ np.asarray(other))
    # (entries this large are scaled before the product, which would overflow)
    same((1e-40 * w * J) @ np.full(3, 1e90), (1e-40 * w[:, None] * ref * 1e90).sum(axis=1), rtol=1e-9)
    assert all(np.isfinite(b).all() for b in before)


def test_gram_that_overflows_with_both_signs():  # _design.py:508
    d = pd.DataFrame({"x": [1e200, 1e200], "z": [1e200, -1e200]})
    G = model_matrix("~ 0 + x + z", d, materializer=M).crossprod()
    np.testing.assert_array_equal(G, [[np.inf, np.nan], [np.nan, np.inf]])  # (inf - inf in the sum of the rows)


def test_solves_with_different_matrices():  # _graph.py:105
    x = np.random.default_rng(2).normal(size=(30, 3))
    y, w = x @ np.ones(3) + 1, np.linspace(1, 3, 30)
    D = XtX.from_array(x)
    with design_fuse() as out:
        b = out.input(x.T @ y)
        out.output(a=np.linalg.solve(D.crossprod(), b), b=np.linalg.solve(D.crossprod(weights=w), b),
                   c=np.linalg.inv(D.crossprod()), d=np.linalg.inv(D.crossprod(weights=w)))
    A, W = x.T @ x, x.T @ (w[:, None] * x)
    same(out["a"], np.linalg.solve(A, x.T @ y), rtol=1e-9)
    same(out["b"], np.linalg.solve(W, x.T @ y), rtol=1e-9)
    same(out["c"], np.linalg.inv(A), rtol=1e-9)
    same(out["d"], np.linalg.inv(W), rtol=1e-9)


@pytest.mark.parametrize("kind", ["memory", "remote"])
def test_a_sum_of_lookups_of_two_groupings_varies_within_both(data, remote, kind):  # _graph.py:141
    D = model_matrix("~ x + z", data, materializer=M).__wrapped__ if kind == "memory" else remote
    y = XtX.from_array(data[["y"]].to_numpy()) if kind == "memory" else D.column("y")

    def fit():
        g = design_groups(D, data["g"] if kind == "memory" else "g")
        h = design_groups(D, data["h"] if kind == "memory" else "h")
        u = g @ design_statistic(y, "mean", by=g) + h @ design_statistic(y, "mean", by=h)
        return [design_statistic(u, stat, by=k) for stat in ("var", "varying") for k in (g, h)]

    u = data["g"].map(data.groupby("g")["y"].mean()) + data["h"].map(data.groupby("h")["y"].mean())
    with design_fuse() as out:
        a, b, c, d = fit()
        out.output(a=a, b=b, c=c, d=d)
    ref = [f(u.groupby(data[k])) for f in (lambda x: x.var(), lambda x: x.nunique().max() > 1) for k in "gh"]
    for got, want in zip(out.values(), ref):
        same(np.ravel(got), want, rtol=1e-9)


def test_sums_divided_by_a_column_of_counts(remote):  # _remote_groups.py:507
    y = remote.column("y")
    g = design_groups(remote, "g", lazy=True)
    s = g.T @ y
    out = np.asarray(s / g.counts[:, None])  # (as numpy: a vector less one axis than the counts)
    v, n = np.asarray(s), np.asarray(g.counts, dtype=float)
    assert out.shape == (4, 4)
    same(out, v / n[:, None])
    same(g.T @ y / g.counts, v / n)


def test_a_scope_inside_a_scope_is_an_error():  # _graph.py:291
    D = XtX.from_array(np.arange(6.0).reshape(3, 2))
    with design_fuse() as out:
        out.output(a=D.crossprod())
        with pytest.raises(RuntimeError, match="nest scopes"), design_fuse():
            pass


@pytest.mark.parametrize("far", [3e3, 1e6])  # (X'X tells the rank only for the first)
def test_a_column_shifted_by_an_aliased_one(far):  # _qr.py:354
    r = np.random.default_rng(4)
    n = 200
    g = r.choice(list("abc"), n)
    d = pd.DataFrame({"x": far + r.normal(size=n), "g": g, "h": g})
    y = r.normal(size=n)
    D = model_matrix("~ h + g + x:g", d, materializer=M).__wrapped__  # (the columns of g are aliased, and shift x:g)
    q = XtX.qr(D)
    assert q.rank == 6 and D.p == 8
    X = np.asarray(D)
    keep = q.pivot[:q.rank]
    c = d["x"].mean()
    Z = np.column_stack([X[:, :3], *(X[:, [j]] * (d["x"].to_numpy() - c)[:, None] / d["x"].to_numpy()[:, None] for j in keep[3:])])
    ref = Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    same(q.fitted(y), ref, atol=1e-7)
    same(X[:, keep] @ q.coef(y)[keep], ref, atol=1e-7)
    same(np.abs(np.diag(q.R())[:6]), np.abs(np.diag(np.linalg.qr(X[:, keep])[1])), rtol=1e-8)


def test_a_dense_design_without_an_intercept_is_not_centered():  # _qr.py:312
    r = np.random.default_rng(5)
    x = r.normal(size=100)
    X = np.column_stack([1e4 + x, 1e4 + r.normal(size=100), 1e4 + 2 * x])
    y = X @ np.array([1.0, 2.0, 3.0]) + r.normal(size=100)
    q = XtX.qr(X)
    same(q.coef(y), np.linalg.lstsq(X, y, rcond=None)[0], rtol=1e-6)
    same(np.abs(q.R()), np.abs(np.linalg.qr(X)[1]), rtol=1e-6, atol=1e-6)


def test_rows_of_a_dense_design_keep_its_names():  # _design.py:656
    D = XtX.from_array(np.arange(6.0).reshape(3, 2), names=["a", "b"])
    assert list(D[[2, 0]].columns) == list(D[1:].columns) == ["a", "b"]


def test_tables_of_lookups_wait_for_their_own_connection(data):  # _remote_source.py:121
    duckdb = pytest.importorskip("duckdb")
    pair = [duckdb.connect(), duckdb.connect()]
    for con in pair:
        con.register("d", data)
        con.execute("CREATE TABLE t AS SELECT * FROM d")

    def lookup(con):
        D = model_matrix("~ x", con, materializer=M, materializer_params={"table": "t"}).__wrapped__
        G = design_groups(D, "g")
        assert np.asarray(G @ np.arange(4.0)).shape == (len(data),)

    def count(con):
        return con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE temporary AND table_name LIKE '%xtx%'").fetchall()[0][0]

    lookup(pair[0])
    gc.collect()
    assert count(pair[0]) > 0
    for con in pair[::-1]:  # (the statements on the second connection leave the table of the first in the list)
        model_matrix("~ x", con, materializer=M, materializer_params={"table": "t"}).crossprod()
    assert count(pair[0]) == 0


def test_batches_must_return_the_same_names(data):  # _reduce.py:134
    D = model_matrix("~ x", data, materializer=M)
    parts = [data[:30], data[30:]]
    seen = []

    def f(X):
        seen.append(X.n)
        return {"n": X.n} if len(seen) == 1 else {"n": X.n, "more": 1}

    with pytest.raises(ValueError, match="same names"):
        XtX.design_reduce(XtX.from_batches(D, lambda i: parts[i], n_chunks=2), f)


def test_where_gives_every_column(data, remote):  # _remote_columns.py:954
    B = np.array([[1.0, 0.0], [2.0, 1.0], [0.5, -1.0]])
    c = XtX.where(remote.column("y") > 0, remote @ B, 0.0)
    ref = np.where(data[["y"]] > 0, np.column_stack([np.ones(len(data)), data[["x", "z"]]]) @ B, 0.0)
    assert c.shape == ref.shape
    same(np.sort(c.to_numpy(), axis=0), np.sort(ref, axis=0))
