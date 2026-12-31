"""design_fuse() (_fuse.py, core/fuse.c): the results of the operations called one by one, with fewer queries."""

from __future__ import annotations

import re
import sqlite3

import numpy as np
import pandas as pd
import pytest
from _frames import duckdb
from formulaic import model_matrix

import XtX
from XtX import _core, _fuse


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
        with XtX.design_fuse() as z:
            wy = w * y
            z.output(xtx=D.crossprod(), yty=y @ y, xtwy=D.T @ wy, ytwy=y @ wy)
        return z

    out = {
        "xtx": lambda: D.crossprod(),
        "xty": lambda: D.T @ y,
        "xtwx": lambda: D.T @ (w[:, None] * D),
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
    out = XtX.design_fuse(**{k: ops[k] for k in names})
    return out, D._log[n:]


def test_results(ops):
    D, _, f = ops
    alone = {k: v() for k, v in f.items()}
    r = np.random.default_rng(1)
    same(run(D, f, list(f))[0], alone)
    for _ in range(20):
        pick = list(r.permutation(list(f))[:r.integers(2, 9)])
        same(run(D, f, pick)[0], {k: alone[k] for k in pick})
    assert _fuse._state.todo is None


def test_queries(ops):
    D, _, f = ops
    # Factor cells and scalar totals each get a query. Equal keys still share one.
    for names, count in ((["xtx", "xty", "ss", "m", "cs", "xtwx", "xtwy", "min", "max"], 2),
                         (["p"], 2), (["p", "xtx"], 2), (["ss", "zz", "m"], 1)):
        q = run(D, f, names)[1]
        assert len(q) == count, names
        assert sum(" GROUP BY " in sql for sql in q) == count - 1
        for sql in q:
            sums = re.split(r" AS __xtx_a\d+(?:, )?", sql.split(") SELECT ")[-1].split(" FROM b")[0])
            assert len(sums) == len(set(sums))
    assert len(run(D, f, ["s1", "xtx", "xty"])[1]) == 2


def test_memory(data):
    D = model_matrix("~ x + f", data, materializer=M)
    z = XtX.design_fuse(b=lambda: D.crossprod(), a=lambda: 1)
    assert list(z) == ["b", "a"] and z["a"] == 1
    np.testing.assert_array_equal(z["b"], D.crossprod())
    assert XtX.design_fuse() == {}
    with pytest.raises(TypeError, match="`a` must be a function"):
        XtX.design_fuse(a=D.crossprod())
    with pytest.raises(ZeroDivisionError):
        XtX.design_fuse(a=lambda: 1, b=lambda: 1 / 0, c=lambda: [][1])


def test_dependencies():
    assert XtX.design_fuse(a=lambda: 2, b=lambda a: a + 1, c=lambda b, a: a * b) == {"a": 2, "b": 3, "c": 6}
    assert XtX.design_fuse(a=lambda: 2, b=lambda a=5: a, c=lambda *args, **kw: len(args) + len(kw)) == {
        "a": 2, "b": 5, "c": 0}
    assert XtX.design_fuse(a=lambda: 2, b=dict) == {"a": 2, "b": {}}
    for bad in ({"a": lambda b: b, "b": lambda: 1}, {"a": lambda a: a}):
        with pytest.raises(TypeError, match="not the name of a function before it"):
            XtX.design_fuse(**bad)
    ran = []
    with pytest.raises(ZeroDivisionError):
        XtX.design_fuse(a=lambda: 1 / 0, b=lambda a: ran.append(a), c=lambda b: ran.append(b))
    assert not ran and _fuse._state.todo is None and not _fuse._state.waiting


def test_variables_in_another_order(data):
    """The same rows, so one statement."""
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT * FROM data")
    A, B = (model_matrix(f, con, materializer=M, materializer_params={"table": "d"}) for f in ("~ x + z", "~ z + x"))
    con.execute("CALL enable_logging('QueryLog')")
    out = XtX.design_fuse(a=lambda: A.crossprod(), b=lambda: B.crossprod())
    n = con.execute("SELECT COUNT(DISTINCT message) FROM duckdb_logs WHERE type = 'QueryLog' AND contains(message, '__xtx_')"
                    " AND NOT contains(message, 'duckdb_logs')").fetchone()[0]
    assert n == 1
    np.testing.assert_allclose(out["a"], out["b"][np.ix_([0, 2, 1], [0, 2, 1])])
    np.testing.assert_allclose(out["a"], A.crossprod())


def test_regression(ops, data):
    """Each round needs one grouped scan and one global scan."""
    D, y, _ = ops
    n = len(D._log)
    z = XtX.design_fuse(
        xtx=lambda: D.crossprod(),
        xty=lambda: D.T @ y,
        b=lambda xtx, xty: np.linalg.solve(xtx, xty),
        m=lambda: y.mean(),
        rss=lambda b: ((y - D @ b) ** 2).sum(),
        meat=lambda b: D.T @ (((y - D @ b) ** 2)[:, None] * D),
        tss=lambda m: ((y - m) ** 2).sum(),
        r2=lambda rss, tss: 1 - rss / tss,
    )
    assert len(D._log) == n + 4
    assert sum(" GROUP BY " in sql for sql in D._log[n:]) == 2
    k = data.dropna(subset=["x"])
    X = np.asarray(model_matrix("~ x + C(yr) + f", k), dtype=float)
    b = np.linalg.lstsq(X, k["y"], rcond=None)[0]
    e = k["y"].to_numpy() - X @ b
    same({key: z[key] for key in ("b", "rss", "meat")}, {"b": b, "rss": e @ e, "meat": (X * e[:, None] ** 2).T @ X})
    np.testing.assert_allclose(z["r2"], 1 - e @ e / ((k["y"] - k["y"].mean()) ** 2).sum())


def test_errors_and_nesting(ops):
    D, y, f = ops
    bad = D.column("CAST(f AS DOUBLE)")
    with pytest.raises(duckdb.Error):
        XtX.design_fuse(a=f["xtx"], b=lambda: bad.sum(), c=f["ss"])
    assert _fuse._state.todo is None and not _fuse._state.pending

    def caught():
        try:
            return bad.sum()
        except duckdb.Error:
            return -1.0

    same(XtX.design_fuse(a=f["xtx"], b=caught, c=f["ss"]), {"a": f["xtx"](), "b": -1.0, "c": f["ss"]()})
    n = len(D._log)
    z = XtX.design_fuse(a=lambda: XtX.design_fuse(p=f["xtx"], q=f["ss"]), b=f["xty"])
    assert len(D._log) == n + 2
    same(z, {"a": {"p": f["xtx"](), "q": f["ss"]()}, "b": f["xty"]()})
    many = XtX.design_fuse(**{f"v{i}": lambda i=i: (y * i).sum() for i in range(1, 121)})
    np.testing.assert_allclose(list(many.values()), y.sum() * np.arange(1, 121))


def test_other_connection(ops, data):
    D, _, f = ops
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT * FROM data LIMIT 50")
    E = model_matrix("~ x + C(yr) + f", con, materializer=M, materializer_params={"table": "d"})
    same(XtX.design_fuse(a=f["xtx"], b=lambda: E.crossprod()), {"a": f["xtx"](), "b": E.crossprod()})


def test_null_and_nan_sums():
    """A sum over cells: NULL only if there are no values, NaN if there is one."""
    src = ("FROM (SELECT * FROM (VALUES (1, NULL, '1'), (1, NULL, '2'), (2, NULL, 'NaN'), (2, NULL, '4')) t(k, a, b)) "
           "AS s")
    cells = f"SELECT s.k AS __xtx_c1, SUM(CAST(s.b AS DOUBLE)) AS s {src} WHERE TRUE GROUP BY ALL"
    for where in ("TRUE", "s.k = 1", "s.k = 3"):
        items = ", ".join(f"{fn}(CAST(s.{c} AS DOUBLE)) AS {fn}{c}" for fn in ("SUM", "MIN", "MAX") for c in "ab")
        one = f"SELECT COUNT(*) AS n, {items} {src} WHERE {where}"
        two = cells.replace("TRUE", where)
        sql, parts = _core.sql_fuse([one, two], [[2], [2]])
        assert sql == parts == [None, None]
        # With the same keys the shared sums still retain NULL and NaN.
        sql, parts = _core.sql_fuse([one, one], [[2], [2]])
        assert len([q for q in sql if q]) == 1
        k, folds, columns, sets = parts[0]
        assert not folds and not sets
        res = duckdb.sql(sql[k]).df()
        pd.testing.assert_frame_equal(_fuse._part(res, folds, columns, sets), duckdb.sql(one).df(), check_dtype=False)
        # Minima and maxima can still be folded over different keys.
        extrema = ", ".join(f"{fn}(CAST(s.{c} AS DOUBLE)) AS {fn}{c}" for fn in ("MIN", "MAX") for c in "ab")
        one = f"SELECT {extrema} {src} WHERE {where}"
        sql, parts = _core.sql_fuse([one, two.replace("SUM(", "MIN(")], [[2], [2]])
        assert len([q for q in sql if q]) == 1
        k, folds, columns, sets = parts[0]
        assert folds and not sets
        res = duckdb.sql(sql[k]).df()
        pd.testing.assert_frame_equal(_fuse._part(res, folds, columns, sets), duckdb.sql(one).df(), check_dtype=False)


@pytest.mark.parametrize("k,total", [("NULL", 0), ("'a'", 1)])
def test_column_sums_do_not_need_factor_levels(k, total):
    with duckdb.connect() as con:
        con.execute(f"CREATE TABLE d AS SELECT {k}::VARCHAR AS k, 1 AS x")
        D = model_matrix("~ k", con, materializer=M, materializer_params={"table": "d"})
        x = D.column("x")
        start = len(D._log)
        expected = {"a": total, "b": total}
        assert XtX.design_fuse(a=x.sum, b=lambda: (x * x).sum()) == expected
        with XtX.design_fuse() as z:
            z.output(a=x.sum(), b=(x * x).sum())
        assert z["a"] == z["b"] == total
        assert D._pending_levels and len(D._log) == start + 2


@pytest.mark.parametrize("target,method", [(_core, "sql_fuse"), (_fuse, "_part")])
def test_fusion_failure_resumes_all_callers(ops, monkeypatch, target, method):
    _, y, _ = ops

    def fail(*args):
        raise ValueError("injected failure")

    def run():
        return XtX.design_fuse(a=y.sum, b=lambda: (y * y).sum())

    with monkeypatch.context() as patch:
        patch.setattr(target, method, fail)
        with pytest.raises(ValueError, match="injected failure"):
            run()
    assert _fuse._state.todo is None and not _fuse._state.pending
    assert run()["a"] == pytest.approx(y.sum())


def test_quoted_nextval_is_not_shared():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i AS x FROM range(1,4) t(i)")
        con.execute("CREATE SEQUENCE seq START 1")
        D = model_matrix("~ x", con.table("d"), materializer=M)

        def draw():
            return D.T @ "\"nextval\"('seq')"

        out = XtX.design_fuse(a=draw, b=draw)
        assert [out["a"][0], out["b"][0]] == [6, 15]


def test_bare_sum_of_one_on_empty_input():
    with duckdb.connect() as con:
        D = model_matrix("~ x", con.sql("SELECT 1 AS x"), materializer=M)
        sql = "SELECT SUM(1) AS n FROM (SELECT 1 AS x) AS s WHERE FALSE"
        start = len(D._log)
        out = XtX.design_fuse(a=lambda: D._query(sql), b=lambda: D._query(sql))
        assert len(D._log) == start + 1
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
    y = D.column("g")
    monkeypatch.setattr(type(D), "_query_now", stop)
    with pytest.raises(type(error)):
        XtX.design_fuse(a=lambda: D.crossprod(), b=lambda: D.T @ y, c=lambda: y.sum())
    assert len(sent) == 1


@pytest.mark.parametrize("begin", [False, True])
def test_the_error_of_a_shared_statement(begin):
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT i AS x, CASE WHEN i = 7 THEN 'NA' ELSE '2' END AS f FROM range(9) AS r(i)")
    D = model_matrix("~ x", con, materializer=M, materializer_params={"table": "d"})
    if begin:  # (an error ends the transaction: each operation alone would only say that it is aborted)
        con.execute("BEGIN")
    for ops in ({"a": lambda: D.crossprod(), "b": lambda: D.T @ (D.column("f::DOUBLE")[:, None] * D)},
                {"b": lambda: D.T @ (D.column("f::DOUBLE")[:, None] * D), "a": lambda: D.crossprod()}):
        with pytest.raises(duckdb.ConversionException, match="Could not convert string 'NA'"):
            XtX.design_fuse(**ops)
        if begin:
            con.execute("ROLLBACK")
            con.execute("BEGIN")


@pytest.mark.parametrize("remote", [False, True])
def test_labels_of_a_statistic(remote, data):
    """`.index` was the number of the operation in the block."""
    data = data.dropna()
    con = duckdb.connect()
    con.register("d", data)
    D = model_matrix("~ x + z", con, materializer=M, materializer_params={"table": "d"}) if remote else model_matrix("~ x + z", data, materializer=M)
    by = "f" if remote else data["f"]
    want = XtX.design_statistic(D, "mean", by=by)
    with XtX.design_fuse() as out:
        G = D.crossprod()
        s = XtX.design_statistic(D, "mean", by=by)
        assert list(s.index) == list("abcd") and G.ndim == 2
        table = pd.DataFrame(s.values, index=s.index, columns=s.columns)
        out.output(index=s.index, levels=s.levels, columns=s.columns)
    np.testing.assert_array_equal(out["index"], want.index)
    assert [v.tolist() for v in out["levels"].values()] == [list("abcd")]
    assert out["columns"] == want.columns
    pd.testing.assert_frame_equal(table, pd.DataFrame(want.values, index=want.index, columns=want.columns))


def test_a_name_in_an_error_does_not_stop_a_query():
    """The error of a column `timeout` is not a timeout: the message and the statement in it are not read."""
    exc = pytest.importorskip("sqlalchemy.exc")

    from XtX._fuse import _stopped

    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT 'cancelled connection' AS timeout")
    with pytest.raises(duckdb.ConversionException, match="cancelled connection") as e:
        con.execute('SELECT CAST("timeout" AS DOUBLE) FROM d').fetchall()
    assert not _stopped(e.value)
    wrap = exc.OperationalError
    assert not _stopped(wrap("SELECT connection_id FROM timeout", None, sqlite3.OperationalError("no such column")))
    assert _stopped(wrap("SELECT 1", None, sqlite3.OperationalError("interrupted")))
    assert _stopped(duckdb.InterruptException("INTERRUPT Error: Interrupted!"))


def test_sum_keeps_its_own_keys():
    """Folding a scalar sum by f would turn 1 into 0."""
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("""CREATE TABLE d AS SELECT * FROM (VALUES ('a', 1e17), ('b', -1e17), ('a', 1.))
                       AS t(f,y)""")
        X = model_matrix("~ f", con, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "d"})
        y = X.column("y")
        assert y.sum() == 1
        with XtX.design_fuse() as out:
            out.output(total=y.sum(), score=X.T @ y)
        assert out["total"] == 1
        np.testing.assert_array_equal(out["score"], X.T @ y)
