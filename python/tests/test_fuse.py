"""Remote reductions preserve column identity, isolation and error semantics."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from _frames import duckdb
from formulaic import model_matrix

import XtX


M = XtX.FormulaicMaterializer


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(5)
    n = 600
    d = pd.DataFrame({"y": r.normal(size=n), "x": r.normal(size=n), "z": r.normal(size=n), "w": r.random(n),
                      "yr": r.integers(1, 6, n), "f": r.choice(list("abcd"), n), "id": r.integers(1, 80, n)})
    d.loc[4:8, "x"] = np.nan
    d.loc[20:22, "z"] = np.nan
    return d


@pytest.fixture(scope="module", params=["connection", "relation"])
def ops(request, data):
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT * FROM data")

    def design(formula):
        if request.param == "relation":
            return model_matrix(formula, con.table("d"), materializer=M)
        return model_matrix(formula, con, materializer=M, materializer_params={"table": "d"})

    D, D0 = design("~ x + C(yr) + f"), design("~ x")
    y, z, w = (D.column(c) for c in "yzw")
    nan = D.column("CASE WHEN y > 2 THEN CAST('NaN' AS DOUBLE) ELSE y END")
    Z = XtX.column_stack([y, z])
    g, h = XtX.design_groups(D, "id"), XtX.design_groups(D, "yr")
    # (read the levels now: the tests count the queries of the operations alone)
    assert D.p > D0.p and g.G > h.G
    none = D.filter(y > 100)

    def by(*a, **k):
        s = XtX.design_statistic(*a, **k)
        return pd.DataFrame(s.values, index=s.index if hasattr(s, "index") else None).to_numpy()

    def products():
        wy = w * y
        return dict(xtx=D.crossprod(), yty=y @ y, xtwy=D.T @ wy, ytwy=y @ wy)

    out = {
        "xtx": lambda: D.crossprod(),
        "xty": lambda: D.T @ y,
        "xtwx": lambda: D.crossprod(weights=w),
        "xtwy": lambda: D.T @ (w * y),
        "xz": lambda: D.T @ Z,
        "zz": lambda: Z.T @ Z,
        "ss": lambda: (y * y).sum(),
        "m": lambda: y.mean(),
        "min": lambda: y.min(),
        "max": lambda: y.max(),
        "maxnan": lambda: nan.max(),
        "cs": lambda: D.sum(axis=0),
        "cm": lambda: D.mean(axis=0, weights=w),
        "s1": lambda: by(D, "sum", by=g),
        "s2": lambda: by(D, "mean", by=g, weights=w),
        "s3": lambda: by(D, "sum", by=h),
        "p": products,
        "small": lambda: D0.crossprod(),
        "small2": lambda: D0.T @ D0.column("y"),
        "empty": lambda: none.crossprod(),
        "empty2": lambda: none.sum(axis=0),
        "ss2": lambda: ((y - y.mean()) ** 2).sum(),
        "raw": lambda: D.T @ "x * y + 1",
    }
    return D, y, out


def same(a, b):
    if isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            same(a[k], b[k])
    else:
        np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=1e-9)


def run(D, ops, names):
    n = len(D._log)
    out = {k: ops[k]() for k in names}
    return out, D._log[n:]


def test_results(ops):
    D, _, f = ops
    alone = {k: v() for k, v in f.items()}
    r = np.random.default_rng(1)
    same(run(D, f, list(f))[0], alone)
    for _ in range(20):
        pick = list(r.permutation(list(f))[:r.integers(2, 9)])
        same(run(D, f, pick)[0], {k: alone[k] for k in pick})


def test_queries(ops):
    # The temporary projections receive fresh column identifiers at each call.
    def normalize(sql):
        return [re.sub(r"__xtx_f[0-9a-f]{8}_", "__xtx_f_", q) for q in sql]

    D, _, f = ops
    for names in (["xtx", "xty", "ss", "m", "cs", "xtwx", "xtwy", "min", "max"],
                  ["ss", "zz", "m"], ["xtx", "ss", "xty"]):
        start = len(D._log)
        for name in names:
            f[name]()
        expected = D._log[start:]
        assert len(expected) >= len(names)
        assert normalize(run(D, f, names)[1]) == normalize(expected)


def test_variables_in_another_order(data):
    """Each design retains its own column order."""
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT * FROM data")
    A, B = (model_matrix(f, con, materializer=M, materializer_params={"table": "d"}) for f in ("~ x + z", "~ z + x"))
    out = dict(a=A.crossprod(), b=B.crossprod())
    np.testing.assert_allclose(out["a"], out["b"][np.ix_([0, 2, 1], [0, 2, 1])])
    np.testing.assert_allclose(out["a"], A.crossprod())


def test_regression(ops, data):
    """One statement for normal equations and one for regression diagnostics."""
    def moments(X, y):
        return dict(xtx=X.T @ X, xty=X.T @ y, total=np.sum(y))

    def diagnostics(X, b, y):
        e = y - X @ b
        return dict(rss=np.sum(e * e), meat=X.T @ ((e * e)[:, None] * X), yy=np.sum(y * y))

    D, _, _ = ops
    count = D.n
    n = len(D._log)
    first = XtX.design_prepare(moments, D, coefficients=None, fixed={"y": "y"})()
    beta = np.linalg.solve(first["xtx"], first["xty"])
    z = XtX.design_prepare(diagnostics, D, fixed={"y": "y"})(b=beta)
    z["b"] = beta
    z["r2"] = 1 - z["rss"] / (z["yy"] - first["total"]**2 / count)
    assert len(D._log) == n + 2
    k = data.dropna(subset=["x"])
    X = np.asarray(model_matrix("~ x + C(yr) + f", k), dtype=float)
    b = np.linalg.lstsq(X, k["y"], rcond=None)[0]
    e = k["y"].to_numpy() - X @ b
    same({key: z[key] for key in ("b", "rss", "meat")}, {"b": b, "rss": e @ e, "meat": (X * e[:, None] ** 2).T @ X})
    np.testing.assert_allclose(z["r2"], 1 - e @ e / ((k["y"] - k["y"].mean()) ** 2).sum())


def test_many_aggregates_after_error(ops):
    D, y, _ = ops
    with pytest.raises(duckdb.Error):
        D.column("CAST(f AS DOUBLE)").sum()
    many = [(y * i).sum() for i in range(1, 121)]
    np.testing.assert_allclose(many, y.sum() * np.arange(1, 121))


def test_other_connection(ops, data):
    def mixed(X, Z):
        return dict(gram=X.T @ Z)

    D, _, _ = ops
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM data LIMIT 50")
        E = model_matrix("~ x + C(yr) + f", con, materializer=M, materializer_params={"table": "d"})
        with pytest.raises(ValueError, match="connection"):
            XtX.design_prepare(mixed, dict(X=D, Z=E), coefficients=None)


@pytest.mark.parametrize("where", ["TRUE", "s.k = 1", "s.k = 3"])
def test_null_and_nan_sums(where):
    """Read empty, all-NULL and NaN aggregates alongside grouped results."""
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1, NULL, '1'), (1, NULL, '2'), "
                    "(2, NULL, 'NaN'), (2, NULL, '4')) t(k, a, b)")
        D = model_matrix("~ k", con, materializer=M, materializer_params={"table": "d"})
        items = ", ".join(f"{fn}(CAST(s.{c} AS DOUBLE)) AS {fn}{c}" for fn in ("SUM", "MIN", "MAX") for c in "ab")
        one = f"SELECT COUNT(*) AS n, {items} FROM d AS s WHERE {where}"
        cells = f"SELECT k, SUM(CAST(s.b AS DOUBLE)) AS total FROM d AS s WHERE {where} GROUP BY k ORDER BY k"
        out = dict(total=D._query(one), grouped=D._query(cells))
        pd.testing.assert_frame_equal(out["total"], con.execute(one).df())
        pd.testing.assert_frame_equal(out["grouped"], con.execute(cells).df())


@pytest.mark.parametrize("k,total", [("NULL", 0), ("'a'", 1)])
def test_column_sums_do_not_need_factor_levels(k, total):
    with duckdb.connect() as con:
        con.execute(f"CREATE TABLE d AS SELECT {k}::VARCHAR AS k, 1 AS x")
        D = model_matrix("~ k", con, materializer=M, materializer_params={"table": "d"})
        x = D.column("x")
        start = len(D._log)
        expected = {"a": total, "b": total}
        assert dict(a=x.sum(), b=(x * x).sum()) == expected
        assert D._pending_levels and len(D._log) == start + 2


def test_quoted_nextval_is_not_shared():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i AS x FROM range(1,4) t(i)")
        con.execute("CREATE SEQUENCE seq START 1")
        D = model_matrix("~ x", con.table("d"), materializer=M)

        def draw():
            return D.T @ "\"nextval\"('seq')"

        out = dict(a=draw(), b=draw())
        assert [out["a"][0], out["b"][0]] == [6, 15]


def test_bare_sum_of_one_on_empty_input():
    with duckdb.connect() as con:
        D = model_matrix("~ x", con.sql("SELECT 1 AS x"), materializer=M)
        sql = "SELECT SUM(1) AS n FROM (SELECT 1 AS x) AS s WHERE FALSE"
        start = len(D._log)
        out = dict(a=D._query(sql), b=D._query(sql))
        assert len(D._log) == start + 2
        assert all(pd.isna(df.iloc[0, 0]) for df in out.values())


def test_volatile_column_summary_draws_once_per_row():
    with duckdb.connect() as con:
        con.execute("CREATE SEQUENCE seq START 1")
        D = model_matrix("~ x", con.sql("SELECT i AS x FROM range(3) t(i)"), materializer=M)
        z = D.column("nextval('seq')")
        start = len(D._log)
        assert z.sum() == 6
        assert len(D._log) == start + 1
        assert con.execute("SELECT currval('seq')").fetchall()[0][0] == 3
        assert XtX.column_stack([z, z]).sum() == sum(range(4, 10))
        assert con.execute("SELECT currval('seq')").fetchall()[0][0] == 9


@pytest.mark.parametrize("error", [RuntimeError("Query interrupted"), TimeoutError("statement timeout")])
def test_a_stopped_query_is_not_sent_again(error, monkeypatch):
    sent = []

    def stop(D, sql):
        sent.append(sql)
        raise error

    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT range x, range % 3 g FROM range(9)")
    D = model_matrix("x", con, materializer=M, materializer_params={"table": "d"}).__wrapped__
    def reductions(X, y):
        return dict(gram=X.T @ X, score=X.T @ y, total=np.sum(y))

    step = XtX.design_prepare(reductions, D, coefficients=None, fixed={"y": "g"})
    monkeypatch.setattr(type(D), "_query", stop)
    with pytest.raises(type(error)):
        step()
    assert len(sent) == 1


@pytest.mark.parametrize("begin", [False, True])
def test_first_database_error_is_preserved(begin):
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT i AS x, CASE WHEN i = 7 THEN 'NA' ELSE '2' END AS f FROM range(9) AS r(i)")
    D = model_matrix("~ x", con, materializer=M, materializer_params={"table": "d"})
    if begin:  # (an error ends the transaction: each operation alone would only say that it is aborted)
        con.execute("BEGIN")
    for ops in ({"a": lambda: D.crossprod(), "b": lambda: D.crossprod(weights="f::DOUBLE")},
                {"b": lambda: D.crossprod(weights="f::DOUBLE"), "a": lambda: D.crossprod()}):
        with pytest.raises(duckdb.ConversionException, match="Could not convert string 'NA'"):
            for operation in ops.values():
                operation()
        if begin:
            con.execute("ROLLBACK")
            con.execute("BEGIN")


@pytest.mark.parametrize("remote", [False, True])
def test_labels_of_a_statistic(remote, data):
    data = data.dropna()
    con = duckdb.connect()
    con.register("d", data)
    D = model_matrix("~ x + z", con, materializer=M, materializer_params={"table": "d"}) if remote else model_matrix("~ x + z", data, materializer=M)
    by = "f" if remote else data["f"]
    want = XtX.design_statistic(D, "mean", by=by)
    g = XtX.design_groups(D, by, lazy=True)
    s = XtX.design_statistic(D, "mean", by=g)
    assert list(s.index) == list("abcd")
    table = pd.DataFrame(s.to_numpy(), index=s.index, columns=s.columns)
    out = dict(index=s.index, levels=s.levels, columns=s.columns)
    np.testing.assert_array_equal(out["index"], want.index)
    assert [v.tolist() for v in out["levels"].values()] == [list("abcd")]
    assert out["columns"] == want.columns
    pd.testing.assert_frame_equal(table, pd.DataFrame(want.values, index=want.index, columns=want.columns))
