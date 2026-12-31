"""Remote designs on databases other than DuckDB: the results are those of the same rows in memory.

SQLite always runs.  The others need a server, named by an environment variable:

    XTX_TEST_POSTGRES="host=localhost user=postgres"           (psycopg)
    XTX_TEST_MYSQL, XTX_TEST_MARIADB="mysql+pymysql://root@localhost:3306/test"  (SQLAlchemy)
    XTX_TEST_TRINO="8080"                                      (the port of a local server with the catalog "memory")
    XTX_TEST_SPARK=1                                           (a local session of pyspark)
"""

from __future__ import annotations

import gc
import locale
import os
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX
from XtX import _core
from XtX._remote_dialects import DialectConnection

M = XtX.FormulaicMaterializer
# (the workers of pytest-xdist share the server)
DATA, OTHER = (t + os.environ.get("PYTEST_XDIST_WORKER", "") for t in ("xtx_d", "xtx_e"))


def _rows(d):
    return [tuple(None if v is None or v != v else v.item() if hasattr(v, "item") else v for v in r)
            for r in d.itertuples(index=False)]


def _data(n=400):
    r = np.random.default_rng(1)
    d = pd.DataFrame({
        "id": np.arange(n), "y": r.normal(size=n), "x": r.normal(size=n), "w": r.uniform(0.5, 2, n),
        "Big": r.normal(size=n) * 1e3, "i": r.integers(0, 4, n), "b": r.integers(0, 2, n).astype(bool),
        "f": r.choice(["a", "A", "it's", 'q"\\`', "é"], n), "g": r.choice(["u", "v", "w", "z"], n)})
    d.loc[:4, "x"] = np.nan
    d["f"] = d["f"].astype(object)
    d.loc[10:12, "f"] = None
    return d


def _create(run, many, types, quote, mark):
    d = _data()
    dbl, integer, boolean, text = types
    kinds = dict(id=integer, y=dbl, x=dbl, w=dbl, Big=dbl, i=integer, b=boolean, f=text, g=text)
    run(f"DROP TABLE IF EXISTS {DATA}")
    run(f"CREATE TABLE {DATA} (%s)" % ", ".join(f"{quote}{c}{quote} {t}" for c, t in kinds.items()))
    many(f"INSERT INTO {DATA} VALUES (%s)" % ", ".join([mark] * len(kinds)), _rows(d))
    return d


def _sqlite(**kw):
    con = sqlite3.connect(":memory:", **kw)
    _create(con.execute, con.executemany, ("REAL", "INTEGER", "BOOLEAN", "TEXT"), '"', "?")
    return con


def _postgres():
    con = pytest.importorskip("psycopg").connect(os.environ["XTX_TEST_POSTGRES"], autocommit=True)
    _create(con.execute, con.cursor().executemany, ("DOUBLE PRECISION", "INTEGER", "BOOLEAN", "TEXT"), '"', "%s")
    return con


def _alchemy(variable):
    def make():
        # (no open transaction, which would keep other tests in this process from replacing the table)
        con = pytest.importorskip("sqlalchemy").create_engine(os.environ[variable], isolation_level="AUTOCOMMIT").connect()
        _create(con.exec_driver_sql, con.exec_driver_sql, ("DOUBLE", "INTEGER", "BOOLEAN", "VARCHAR(20)"), "`", "%s")
        con.commit()
        return con

    return make


def _trino():
    con = pytest.importorskip("trino").dbapi.connect(
        host="127.0.0.1", port=int(os.environ["XTX_TEST_TRINO"]), user="xtx", catalog="memory", schema="default")

    def run(sql):
        con.cursor().execute(sql).fetchall()

    def many(sql, rows):
        def text(v):
            return "NULL" if v is None else "'%s'" % v.replace("'", "''") if isinstance(v, str) else (
                f"DOUBLE '{v!r}'" if isinstance(v, float) else str(v))

        run(sql.split(" VALUES")[0] + " VALUES " + ", ".join("(%s)" % ", ".join(map(text, r)) for r in rows))

    _create(run, many, ("DOUBLE", "INTEGER", "BOOLEAN", "VARCHAR"), '"', "?")
    return con


def _spark():
    session = pytest.importorskip("pyspark.sql").SparkSession.builder.master("local[2]").config(
        "spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "2").getOrCreate()
    d = _data()
    names = "id long, y double, x double, w double, Big double, i int, b boolean, f string, g string"
    session.createDataFrame(_rows(d), names).createOrReplaceTempView(DATA)
    return session


CONNECT = {"sqlite": _sqlite, "postgres": _postgres, "mysql": _alchemy("XTX_TEST_MYSQL"),
           "mariadb": _alchemy("XTX_TEST_MARIADB"), "trino": _trino, "spark": _spark}


@pytest.fixture(scope="module", params=list(CONNECT))
def con(request):
    if request.param != "sqlite" and f"XTX_TEST_{request.param.upper()}" not in os.environ:
        pytest.skip(f"XTX_TEST_{request.param.upper()} is not set")
    return CONNECT[request.param]()


FORMULAS = ["y ~ x * f", "y ~ f * g + np.log(w)", "y ~ C(i) + b + Big", "y ~ 0 + g:x + i", "y ~ 1",
            "y ~ x + f + g + C(i)", "y ~ C(f):g + I(x**2) + x:w"]


def _big(con):
    """The column with a capital: Trino stores every name in lower case."""
    return "big" if type(con).__module__.startswith("trino") else "Big"


def _pair(con, formula):
    formula = formula.replace("Big", _big(con))
    r = model_matrix(formula, con, materializer=M, materializer_params={"table": DATA})
    m = model_matrix(formula, _data().rename(columns={"Big": _big(con)}), materializer=M)
    assert list(r.rhs.columns) == list(m.rhs.columns)
    assert r.rhs.shape == m.rhs.shape
    return r, m


@pytest.mark.parametrize("formula", FORMULAS)
def test_products(con, formula):
    r, m = _pair(con, formula)
    d = _data().loc[m.rhs.index]
    R, D = r.rhs, m.rhs
    p = D.shape[1]
    np.testing.assert_allclose(R.crossprod(), D.crossprod(), atol=1e-8)
    np.testing.assert_allclose(R.T @ (R.column("w")[:, None] * R), D.T @ (d["w"].to_numpy()[:, None] * D), atol=1e-8)
    np.testing.assert_allclose(np.ravel(R.T @ r.lhs), D.T @ d["y"].to_numpy(), atol=1e-8)
    np.testing.assert_allclose(R.mean(), D.mean(), atol=1e-10)
    np.testing.assert_allclose(np.asarray(R.sum(weights="w")), np.asarray(D.sum(weights=d["w"])), atol=1e-8)
    a, b = XtX.design_statistic(R, "sum", by="g"), XtX.design_statistic(D, "sum", by=d["g"])
    np.testing.assert_allclose(a.values[np.argsort(a.index)], b.values[np.argsort(b.index)], atol=1e-8)
    e, u = r.lhs - R @ np.arange(p), d["y"].to_numpy() - D @ np.arange(p)
    np.testing.assert_allclose((e**2).sum(), (u**2).sum())
    np.testing.assert_allclose(R.T @ ((e**2) * R), D.T @ ((u**2)[:, None] * D))
    for stat in ("sum", "mean"):
        for w, v in ((None, None), ("w", d["w"])):
            a, b = (XtX.design_statistic(X, stat, by="g", weights=i) for X, i in ((e * R, w), (u * D, v)))
            np.testing.assert_allclose(a.values[np.argsort(a.index)], b.values[np.argsort(b.index)], atol=1e-8)


def test_factor_products(con):
    r, m = _pair(con, "y ~ f * g + C(i)")
    np.testing.assert_allclose(r.rhs.crossprod(), m.rhs.crossprod())
    y = _data().loc[m.rhs.index, "y"].to_numpy()
    np.testing.assert_allclose(np.ravel(r.rhs.T @ r.lhs), m.rhs.T @ y, atol=1e-9)


@pytest.mark.parametrize("formula", ["y ~ x + f", "y ~ I(x + 1000.0) * g", "y ~ x + I(2.0 * x) + C(i)"])
def test_qr(con, formula):
    r, m = _pair(con, formula)
    d = _data().loc[m.rhs.index]
    s = np.sqrt(d["w"].to_numpy())
    S = np.sqrt(r.rhs.column("w"))
    for R, D, u, v in ((r.rhs, m.rhs, r.lhs, d["y"].to_numpy()), (S * r.rhs, s * m.rhs, S * r.lhs, s * d["y"].to_numpy())):
        q, k = XtX.qr(R), XtX.qr(D)
        assert q.rank == k.rank
        np.testing.assert_array_equal(q.pivot, k.pivot)
        np.testing.assert_allclose(q.R(), k.R(), atol=1e-8)
        np.testing.assert_allclose(np.ravel(q.coef(u)), k.coef(v), rtol=1e-7)
        np.testing.assert_allclose((q.resid(u) ** 2).sum(), (k.resid(v) ** 2).sum())


def test_columns_filters_and_batches(con):
    r, m = _pair(con, "y ~ x * f")
    d = _data().loc[m.rhs.index]
    R, D = r.rhs, m.rhs
    x = d["x"].to_numpy()
    keep = (x > 0) & (d["i"] != 2).to_numpy()
    F = R.filter((R.column("x") > 0) & (R.column("i") != 2))
    np.testing.assert_allclose(F.crossprod(), D[keep].crossprod())
    c = R.column("x")
    for fun in (np.exp, np.abs, lambda v: np.log(np.abs(v)), lambda v: np.sqrt(np.abs(v)), np.log,
                lambda v: 2**v, lambda v: XtX.where(v > 0, v, 0), lambda v: np.maximum(v, 0.5),
                lambda v: np.minimum(v, 0.5), lambda v: np.isnan(v) * 1.0, lambda v: 1 / (1 + np.exp(-v))):
        with np.errstate(all="ignore"):
            u = fun(x)
        got = fun(c)
        if np.isnan(u).any():
            assert np.isnan(got.sum())
        else:
            np.testing.assert_allclose([got.sum(), got.mean()], [u.sum(), u.mean()])
    V = np.linalg.inv(D.crossprod())
    q = XtX.quadratic_diagonal(R, V)
    np.testing.assert_allclose(q.sum(), D.shape[1])
    np.testing.assert_allclose(XtX.design_reduce(R, lambda Z: Z.crossprod()), D.crossprod())


@pytest.mark.parametrize("key", ["g", "i", "f", "b"])
def test_matrix_algebra_of_columns(con, key):
    """The within transformation, by hand."""
    r, m = _pair(con, "y ~ x * f")
    d = _data().loc[m.rhs.index]
    R, D = r.rhs, m.rhs

    def within(D, col, g):
        Z = XtX.column_stack([D, col("y"), col("x")])
        Z = Z - g @ ((g.T @ Z) / g.counts[:, None])
        Z = XtX.column_stack([Z, col("w")])
        return Z.T @ Z, Z.T @ (col("w")[:, None] * Z), Z.T @ D, (Z @ np.ones((Z.shape[1], 2))).sum(axis=0), \
            col("y") @ Z

    got = within(R, R.column, XtX.design_groups(R, key))
    lazy = XtX.design_groups(R, key, lazy=True)
    for a, b in zip(within(R, R.column, lazy), got):
        np.testing.assert_allclose(a, b, atol=1e-7)
    if key == "g":
        groups = [XtX.design_groups(R, k) for k in ("g", "i")]

        def twice(z):
            for group in groups:
                z = z - group @ ((group.T @ z) / group.counts[:, None])
            return z.T @ z

        with XtX.design_fuse() as out:
            out.output(gram=twice(R))
        np.testing.assert_allclose(out["gram"], twice(R), atol=1e-7)
    s = lazy.T @ R
    np.testing.assert_allclose(s.T @ s, np.asarray(s).T @ np.asarray(s), atol=1e-7)
    for a, b in zip(got, within(D, lambda v: d[v].to_numpy(float), XtX.design_groups(D, d[key]))):
        np.testing.assert_allclose(a, b, atol=1e-7)


def test_a_column_with_a_missing_value_is_missing(con):
    R = _pair(con, "y ~ g")[0].rhs
    assert np.isnan(np.asarray(R.T @ "x")).any()
    assert np.isnan(R.T @ (R.column("x")[:, None] * R)).any()
    Z = XtX.column_stack([R.column("x"), R.column("w")])
    assert np.isnan(Z.T @ Z).tolist() == [[True, True], [True, False]]


def test_dot_and_unknown_tables(con):
    names = model_matrix("~ .", con, materializer=M, materializer_params={"table": DATA}).columns
    assert {"x", _big(con), "i"} <= set(names)
    with pytest.raises(Exception):
        model_matrix("~ x", con, materializer=M, materializer_params={"table": "xtx_nothing"})


def test_infinity_is_never_a_missing_value(con):
    with np.errstate(all="ignore"):
        try:
            R = model_matrix("~ np.log(i)", con, materializer=M, materializer_params={"table": DATA})
            XX = R.crossprod()
        except Exception:
            return  # a database without infinity
    assert R.shape[0] == len(_data())
    assert not np.isfinite(XX).all()


def _name(con):
    return DialectConnection(con).dialect


def _table(con, columns, rows):
    """The table OTHER, on the databases that make one with these words."""
    if _name(con) in ("spark", "trino"):
        pytest.skip("no table of these types")
    run = getattr(con, "exec_driver_sql", None) or con.cursor().execute
    run(f"DROP TABLE IF EXISTS {OTHER}")
    run(f"CREATE TABLE {OTHER} ({columns})")
    run(f"INSERT INTO {OTHER} VALUES " + ", ".join(rows))
    if hasattr(con, "exec_driver_sql"):
        con.commit()


def _design(con, formula):
    return model_matrix(formula, con, materializer=M, materializer_params={"table": OTHER})


U1, U2 = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"


@pytest.mark.parametrize("database, kind, keys", [
    ("postgres", "CHAR(3)", ["ab", "c", "ab", "C"]), ("postgres", "UUID", [U1, U2, U1, U1]),
    ("postgres", "CITEXT", ["a", "b", "A", "a"]), ("sqlite", "TEXT COLLATE NOCASE", ["a", "b", "A", "a"]),
    ("mysql", "VARCHAR(5)", ["a", "b", "A", "a"]), ("mariadb", "VARCHAR(5)", ["a", "b", "A", "a"]),
    ("mysql", "CHAR(3)", ["ab", "c", "ab", "C"]), ("mariadb", "CHAR(3)", ["ab", "c", "ab", "C"])])
def test_text_types_with_a_comparison_of_their_own(con, database, kind, keys):
    if _name(con) != database:
        pytest.skip("another database")
    if kind == "CITEXT":
        try:
            con.execute("CREATE EXTENSION IF NOT EXISTS citext")
        except Exception:
            pytest.skip("no extension citext")
    y = np.array([1.0, 2, 4, 8])
    _table(con, f"y DOUBLE PRECISION, k {kind}", [f"({v}, '{k}')" for v, k in zip(y, keys)])
    R = _design(con, "~ 0 + k")
    D = model_matrix("~ 0 + k", pd.DataFrame({"y": y, "k": keys}), materializer=M)
    np.testing.assert_array_equal(R.crossprod(), D.crossprod())
    np.testing.assert_array_equal(R.T @ "y", D.T @ y)
    for lazy in (True, False):
        g = XtX.design_groups(R, "k", lazy=lazy)
        z = R.column("y") - g @ ((g.T @ R.column("y")) / g.counts)
        np.testing.assert_allclose((z**2).sum(), ((y - np.asarray(D) @ ((D.T @ y) / np.diag(D.crossprod())))**2).sum())


@pytest.mark.parametrize("zone", [False, True])
def test_groups_by_a_time(con, zone):
    """Times to the microsecond, dates and times of day, whose values go back to the database."""
    name = _name(con)
    if name not in ("postgres", "mysql", "mariadb") or (zone and name != "postgres"):
        pytest.skip("another database")
    i = np.arange(300)
    kind = "TIMESTAMP WITH TIME ZONE" if zone else "TIMESTAMP" if name == "postgres" else "DATETIME(6)"
    _table(con, f"x INTEGER, s {kind}, d DATE, h TIME(6)" + " WITH TIME ZONE" * zone, [
        f"({k % 7}, '2024-03-01 10:00:00.{k % 150:06d}', '2024-03-0{k % 5 + 1}', '10:00:00.{k % 3:06d}{'+05:30' * zone}')"
        for k in i])
    if zone:
        con.execute("SET TIME ZONE 'America/New_York'")
    try:
        R = _design(con, "~ x")
        for key, G in (("s", 150), ("d", 5), ("h", 3)):
            g = XtX.design_groups(R, key)
            assert g.G == G
            np.testing.assert_allclose(R.T @ (g @ np.arange(1.0, G + 1)), np.column_stack([i**0, i % 7]).T @ (i % G + 1))
    finally:
        if zone:
            con.execute("RESET TIME ZONE")


@pytest.mark.parametrize("sql, value", [
    ("i / 2", lambda d: d["i"] / 2), ("2 * i / 3", lambda d: 2 * d["i"] / 3), ("i/(1 + i)/2", lambda d: d["i"] / (1 + d["i"]) / 2),
    ("w / -w", lambda d: -np.ones(len(d))), ("i /* a / b */ / 4", lambda d: d["i"] / 4), ("log(w)", lambda d: np.log10(d["w"])),
    ("w / CASE WHEN i = 0 THEN 4 ELSE i END", lambda d: d["w"] / d["i"].replace(0, 4)),
    ("CASE WHEN i > 1 THEN (w)::DOUBLE ELSE (2.5)::DOUBLE END", lambda d: d["w"].where(d["i"] > 1, 2.5))])
def test_expressions_of_duckdb(con, sql, value):
    R = model_matrix("~ 1", con, materializer=M, materializer_params={"table": DATA})
    np.testing.assert_allclose(R.T @ sql, [value(_data()).sum()])


def test_division_by_zero_is_infinite_or_an_error(con):
    x, z = np.array([1.0, -2, 0, 3]), np.array([0.0, 0, 0, 4])
    _table(con, "x DOUBLE PRECISION, z DOUBLE PRECISION, i INTEGER", [f"({a}, {b}, {int(b)})" for a, b in zip(x, z)])
    for ratio in ("I(x / z)", "I(x / i)"):
        if _name(con) in ("mysql", "mariadb"):
            with pytest.raises(Exception, match="out of range"):
                _design(con, f"~ {ratio}").crossprod()
        else:  # (0 / 0 is NaN, a missing value)
            R = _design(con, f"~ {ratio}")
            assert R.shape[0] == 3
            assert R.crossprod()[1, 1] == np.inf
    R = _design(con, "~ x")
    if _name(con) not in ("mysql", "mariadb"):
        assert (R.column("x") / R.column("z") > 1).sum() == 1
        assert (R.column("x") / R.column("z") < -1).sum() == 1


def test_a_sum_that_is_undefined_or_overflows_is_not_a_number(con):
    name = _name(con)
    rows = ["(1.2e154, 1e308, 1)", "(1.2e154, 1e308, 1)", "(1.2e154, 1e308, -1)", "(1, 1, -1)"]
    _table(con, "x DOUBLE PRECISION, y DOUBLE PRECISION, z DOUBLE PRECISION", rows)
    R = _design(con, "~ 0 + z + x")
    big, y = R.column("z") * R.column("y"), R.column("y")
    for f in (lambda: R.crossprod()[1, 1], lambda: y.sum(), lambda: (R.T @ "y")[1], lambda: (big * 10).sum(),
              lambda: XtX.design_statistic(XtX.column_stack([y]), "sum", by=XtX.design_groups(R, "z")).to_numpy().max()):
        if name == "sqlite":
            with np.errstate(all="ignore"):
                assert not np.isfinite(f()), f
        else:
            with pytest.raises(Exception, match="out of range"):
                f()


def test_exp_and_sqrt_outside_their_range(con):
    d = pd.DataFrame({"x": [-800.0, -1, 0, 1, 700], "z": [-1.0, 4, 9, 16, 25]})
    _table(con, "x DOUBLE PRECISION, z DOUBLE PRECISION", [f"({a}, {b})" for a, b in zip(d.x, d.z)])
    with np.errstate(all="ignore"):
        for formula in ("~ np.exp(x)", "~ np.sqrt(z) + x"):
            D = model_matrix(formula, d, materializer=M)
            R = _design(con, formula)
            assert R.shape == D.shape
            np.testing.assert_allclose(R.sum(), D.sum())
        if _name(con) not in ("mysql", "mariadb"):
            c = _design(con, "~ 1").column("x")
            assert np.exp(2 * c).sum() == np.inf
            np.testing.assert_allclose((1 / (1 + np.exp(-2 * c))).sum(), (1 / (1 + np.exp(-2 * d.x))).sum())


def test_backslashes_whatever_the_session_says_of_them(con):
    name = _name(con)
    if name not in ("postgres", "mysql", "mariadb"):
        pytest.skip("no such setting")
    run = getattr(con, "exec_driver_sql", None) or con.execute
    off, on = (("SET standard_conforming_strings = off", "SET standard_conforming_strings = on") if name == "postgres"
               else ("SET sql_mode = 'NO_BACKSLASH_ESCAPES'", "SET sql_mode = DEFAULT"))
    run(off)
    try:
        r, m = _pair(con, "y ~ x + f")
        b = np.arange(1.0, m.rhs.shape[1] + 1)
        np.testing.assert_allclose((r.rhs @ b).sum(), (m.rhs @ b).sum())
        d = _data().loc[m.rhs.index]
        g = XtX.design_groups(r.rhs, "f", lazy=False)
        want = d["y"].to_numpy() - d.groupby("f")["y"].transform("mean").to_numpy()
        z = r.rhs.column("y") - g @ ((g.T @ r.rhs.column("y")) / g.counts)
        np.testing.assert_allclose((z**2).sum(), (want**2).sum())
    finally:
        run(on)


def test_a_level_that_appears_after_the_levels_were_read(con):
    _table(con, "y DOUBLE PRECISION, k VARCHAR(5)", ["(1, 'a')", "(2, 'b')", "(3, 'a')"])
    R = _design(con, "~ k")
    np.testing.assert_array_equal(R.crossprod(), [[3, 1], [1, 1]])
    run = getattr(con, "exec_driver_sql", None) or con.cursor().execute
    run(f"UPDATE {OTHER} SET k = 'new' WHERE y = 2")  # (another number of rows is an error of its own)
    if hasattr(con, "exec_driver_sql"):
        con.commit()
    for f in (lambda: R.T @ "y", lambda: R.T @ (R.column("y")[:, None] * R),
              lambda: XtX.design_statistic(R, "sum", by="y")):
        with pytest.raises(ValueError, match="'new'.* not one of its levels"):
            f()
    for f in (lambda: np.asarray(R @ [1., 2.]), lambda: (R @ [1., 0.]).sum(), lambda: R.sum(axis=1).to_frame(keep="y")):
        with pytest.raises(ValueError, match="not one of its levels: the data changed"):  # (MySQL does not say which)
            f()


def test_a_query_reads_a_truth_value_of_another_query(con):
    sql = ("SELECT SUM(CAST(s.f AS DOUBLE)) AS a, SUM(CAST(s.g AS DOUBLE) * s.w) AS b FROM "
           f"(SELECT t.f AS f, t.w, NOT t.f AS g FROM (SELECT w, i > 1 AS f FROM {DATA}) AS t) AS s")
    d, got = _data(), DialectConnection(con).execute(sql).fetchall()[0]
    np.testing.assert_allclose(np.array(got, dtype=float), [(d["i"] > 1).sum(), d["w"][d["i"] <= 1].sum()])


def test_an_engine_leaves_no_transaction_open():
    if "XTX_TEST_POSTGRES" not in os.environ:
        pytest.skip("XTX_TEST_POSTGRES is not set")
    psycopg = pytest.importorskip("psycopg")
    engine = pytest.importorskip("sqlalchemy").create_engine(
        "postgresql+psycopg://", creator=lambda: psycopg.connect(os.environ["XTX_TEST_POSTGRES"]))
    _postgres().close()
    R = model_matrix("~ x", engine, materializer=M, materializer_params={"table": DATA})
    XX = R.crossprod()
    with psycopg.connect(os.environ["XTX_TEST_POSTGRES"], autocommit=True) as other:
        assert other.execute("SELECT COUNT(*) FROM pg_stat_activity WHERE state LIKE 'idle in transaction%'").fetchone() == (0,)
    with pytest.raises(Exception, match="nothing"):
        R.T @ "nothing"
    np.testing.assert_array_equal(R.crossprod(), XX)


@pytest.fixture(params=["sqlite", "postgres", "mysql", "mariadb"])
def engine(request, tmp_path):
    """An engine that has one connection, and the garbage collector off: what waits for it keeps the connection."""
    sa = pytest.importorskip("sqlalchemy")
    pool = dict(poolclass=sa.pool.QueuePool, pool_size=1, max_overflow=0, pool_timeout=0.1)
    if request.param == "sqlite":
        out = sa.create_engine(f"sqlite:///{tmp_path / 'd.db'}", **pool)
        many = ("REAL", "INTEGER", "BOOLEAN", "TEXT"), '"', "?"
    elif f"XTX_TEST_{request.param.upper()}" not in os.environ:
        pytest.skip(f"XTX_TEST_{request.param.upper()} is not set")
    elif request.param == "postgres":
        psycopg = pytest.importorskip("psycopg")
        out = sa.create_engine("postgresql+psycopg://", creator=lambda: psycopg.connect(os.environ["XTX_TEST_POSTGRES"]),
                               **pool)
        many = ("DOUBLE PRECISION", "INTEGER", "BOOLEAN", "TEXT"), '"', "%s"
    else:
        out = sa.create_engine(os.environ[f"XTX_TEST_{request.param.upper()}"], **pool)
        many = ("DOUBLE", "INTEGER", "BOOLEAN", "VARCHAR(20)"), "`", "%s"
    with out.begin() as con:
        _create(con.exec_driver_sql, con.exec_driver_sql, *many)
    gc.collect()
    gc.disable()
    yield out
    gc.enable()
    out.dispose()


def _fit(source, formula="y ~ x + g"):
    return model_matrix(formula, source, materializer=M, materializer_params={"table": DATA})


def _fused(D, y):
    with XtX.design_fuse() as out:
        out.output(a=D.crossprod(), b=D.sum())


def _looked_up(D, y):
    g = XtX.design_groups(D, "g")
    return (y - g @ np.arange(4.0)).sum()


@pytest.mark.parametrize("use", [
    lambda D, y: None, lambda D, y: D.T @ (D.column("w")[:, None] * D), lambda D, y: D.T @ y, lambda D, y: D.sum(),
    lambda D, y: ((y - D @ np.ones(D.p))**2).sum(), lambda D, y: D.filter(D.column("x") > 0).crossprod(),
    lambda D, y: (y * D).crossprod(), lambda D, y: XtX.design_statistic(D, "mean", by="g"), _looked_up, _fused,
    lambda D, y: XtX.qr(D), lambda D, y: (repr(D), repr(y), D.model_spec, D.n)],
    ids=["none", "weights", "response", "sum", "residuals", "filter", "scaled", "by", "lookup", "fuse", "qr", "text"])
def test_an_engine_has_its_connection_back_with_the_design(engine, use):
    def fit(formula):  # (formulaic reads the variables of this function, among them the design)
        r = _fit(engine, formula)
        use(r.rhs, r.lhs)

    for formula in ("y ~ x", "y ~ x + g", "y ~ ."):
        fit(formula)
        assert engine.pool.checkedout() == 0


def test_an_engine_has_its_connection_back_after_an_error(engine):
    for formula, params in (("y ~ nothing", {"table": DATA}), ("y ~ x", {"table": "nothing"}), ("y ~ .", {"table": "nothing"})):
        with pytest.raises(Exception, match="nothing") as error:
            model_matrix(formula, engine, materializer=M, materializer_params=params)
        assert engine.pool.checkedout() == 0, error  # (the frames of the error are alive)


def test_an_engine_lends_a_connection_for_each_statement(engine):
    D, y = (lambda r: (r.rhs, r.lhs))(_fit(engine))
    others = [_fit(engine).rhs for _ in range(3)]  # (all are alive, and the pool has one connection)
    g = XtX.design_groups(D, "g", lazy=True)
    assert np.isfinite((2 * y).sum()) and g.G == 4 and np.isfinite(np.asarray(g.T @ y)).all()
    assert engine.pool.checkedout() == 0
    for X in others:
        np.testing.assert_array_equal(X.crossprod(), D.crossprod())
    # until the rows are read, or nothing refers to them
    rows = DialectConnection(engine).execute(f"SELECT id FROM {DATA}")
    assert engine.pool.checkedout() == 1 and len(rows.fetchall()) == 400 and engine.pool.checkedout() == 0
    rows = DialectConnection(engine).execute(f"SELECT id FROM {DATA}")
    del rows
    assert engine.pool.checkedout() == 0

    def fail(X):
        raise ValueError("no batch")

    with pytest.raises(ValueError, match="no batch") as error:
        XtX.design_reduce(D, fail)
    assert engine.pool.checkedout() == 0, error


def test_two_designs_of_an_engine_share_a_statement(engine):
    statements = []
    X, Z = _fit(engine).rhs, _fit(engine).rhs
    expected = X.crossprod(), Z.sum()
    pytest.importorskip("sqlalchemy").event.listen(engine, "before_cursor_execute", lambda *args: statements.append(args[2]))
    out = XtX.design_fuse(a=lambda: X.crossprod(), b=lambda: Z.sum())
    assert len(statements) == 1
    np.testing.assert_allclose(out["a"], expected[0], rtol=1e-13)
    np.testing.assert_allclose(out["b"], expected[1], rtol=1e-13)


@pytest.fixture
def pool(tmp_path):
    """An engine with a table, and the connections that it has made."""
    sa = pytest.importorskip("sqlalchemy")
    engine, made = sa.create_engine(f"sqlite:///{tmp_path / 'd.db'}", poolclass=sa.pool.QueuePool), []
    sa.event.listen(engine, "connect", lambda con, record: made.append(con))
    with engine.begin() as con:
        _create(con.exec_driver_sql, con.exec_driver_sql, *(("REAL", "INTEGER", "BOOLEAN", "TEXT"), '"', "?"))
    yield engine, made
    engine.dispose()


def test_a_design_survives_the_loss_of_a_connection(pool):
    engine, made = pool
    D = _fit(engine).rhs
    XX = D.crossprod()
    for con in made:
        con.close()
    with pytest.raises(Exception, match="closed database"):
        D.crossprod()
    np.testing.assert_array_equal(D.crossprod(), XX)


def _in_threads(*functions):
    """The values of functions, each in a thread, or the first error."""
    out, errors = [None] * len(functions), []

    def run(i):
        try:
            out[i] = functions[i]()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(functions))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return out


def test_threads_compute_on_a_design_of_an_engine_at_the_same_time(pool):
    sa, (engine, _) = pytest.importorskip("sqlalchemy"), pool
    expected, D, statements = _fit(engine).rhs.sum(), _fit(engine).rhs, []
    sa.event.listen(engine, "before_cursor_execute", lambda *args: statements.append(args[2]))
    assert _in_threads(*[lambda: D.p] * 4) == [len(expected)] * 4 and len(statements) == 1  # (one reads the levels of g)
    both = threading.Barrier(2)  # (each statement waits for that of the other thread)
    sa.event.listen(engine, "after_cursor_execute", lambda *args: both.wait(10))
    for out in _in_threads(D.sum, D.sum):
        np.testing.assert_array_equal(out, expected)


def test_threads_take_turns_on_the_one_connection_of_a_static_pool():
    sa = pytest.importorskip("sqlalchemy")
    raw, lent = _sqlite(check_same_thread=False), []  # (the usual engine of a SQLite database that is in memory)
    raw.commit()
    engine = sa.create_engine("sqlite://", creator=lambda: raw, poolclass=sa.pool.StaticPool)
    D = _fit(engine).rhs
    expected = D.sum()
    sa.event.listen(engine, "checkout", lambda *args: lent.append(1))
    sa.event.listen(engine, "after_cursor_execute", lambda *args: time.sleep(0.002))
    sa.event.listen(engine, "checkin", lambda *args: lent.append(-1))
    for out in _in_threads(*[D.sum] * 4):
        np.testing.assert_array_equal(out, expected)
    assert lent == [1, -1] * 4


class _Alone:
    """A connection of sqlite3 that counts the statements that start before the rows of another are read."""

    def __init__(self):
        self.con = _sqlite(check_same_thread=False)
        self.open = self.mixed = 0

    def cursor(self):
        return _AloneCursor(self)


class _AloneCursor:
    def __init__(self, con):
        self.con, self.cursor = con, con.con.cursor()
        self.close = self.cursor.close

    def execute(self, sql):
        self.con.mixed += self.con.open > 0
        self.con.open += 1
        self.cursor.execute(sql)
        self.description = self.cursor.description
        time.sleep(0.002)

    def fetchmany(self, n):
        rows = self.cursor.fetchmany(n)
        self.con.open -= not rows
        return rows


_Alone.__module__ = "sqlite3"


def test_designs_of_one_connection_take_turns():
    con = _Alone()
    X, Z = (_fit(con, "~ x + g") for _ in range(2))
    a, b = _in_threads(*[lambda D=D: [D.sum() for _ in range(10)] for D in (X, Z)])
    np.testing.assert_array_equal(a, b)
    assert con.mixed == 0


def test_an_engine_asks_the_server_whether_it_is_mariadb():
    # (SQLAlchemy knows it from the first connection of an engine for mysql://)
    dialect = type("mysql", (), {"name": "mysql", "is_mariadb": False})
    lent = type("Lent", (), {"close": lambda self: None})

    def connect(self):
        dialect.is_mariadb = True
        return lent()

    assert DialectConnection(_stand_in("sqlalchemy.engine.base", "Engine", dialect=dialect, connect=connect)).dialect == "mariadb"


def test_the_connection_of_the_user_stays_as_it_is(engine):
    with engine.connect() as con:
        con.exec_driver_sql(f"CREATE TEMPORARY TABLE {OTHER} AS SELECT * FROM {DATA}")
        con.commit()
        con.exec_driver_sql(f"DELETE FROM {OTHER} WHERE id >= 100")
        for _ in range(3):
            R = model_matrix("~ i", con, materializer=M, materializer_params={"table": OTHER})
            assert R.crossprod()[0, 0] == 100
            del R
        assert con.in_transaction() and not con.closed
        con.rollback()
        assert con.exec_driver_sql(f"SELECT COUNT(*) FROM {OTHER}").fetchall() == [(400,)]


def test_sqlite_reads_every_column_and_joins_by_an_index():
    con = sqlite3.connect(":memory:")
    con.execute(f'CREATE TABLE {OTHER} (y REAL, "#n" REAL, k TEXT)')
    con.executemany(f"INSERT INTO {OTHER} VALUES (?, ?, ?)", [(float(i), float(i % 3), f"g{i % 700}") for i in range(1400)])
    assert list(_design(con, "~ .").columns)[:3] == ["Intercept", "y", "#n"]
    R = _design(con, "~ y")
    g = XtX.design_groups(R, "k", lazy=False)
    np.testing.assert_allclose((g @ np.arange(700.0)).sum(), 2 * sum(range(700)))
    plan = con.execute("EXPLAIN QUERY PLAN " + R._con.translate(R._log[-1])).fetchall()
    assert any("AUTOMATIC" in row[3] for row in plan)


@pytest.mark.parametrize("category, names", [
    ("LC_NUMERIC", ["fr_FR.UTF-8", "de_DE.UTF-8", "fr_CA.UTF-8", "French_France.1252"]),
    ("LC_CTYPE", ["tr_TR.UTF-8", "Turkish_Turkey.1254"])])
def test_the_locale_does_not_change_the_sql(category, names):
    con, category = _sqlite(), getattr(locale, category)
    r, m = _pair(con, "y ~ x + f + C(i)")
    b = np.linspace(0.5, 2.75, m.rhs.shape[1])
    old = locale.setlocale(category)
    for name in names:
        try:
            locale.setlocale(category, name)
            break
        except locale.Error:
            pass
    else:
        pytest.skip("no such locale here")
    try:
        np.testing.assert_allclose((r.rhs @ b).sum(), (m.rhs @ b).sum())
        np.testing.assert_allclose(r.rhs.T @ (r.rhs.column("w")[:, None] * r.rhs),
                                   m.rhs.T @ (_data().loc[m.rhs.index, "w"].to_numpy()[:, None] * m.rhs))
        sets = f"SELECT i, SUM(w) FROM {DATA} GROUP BY GROUPING SETS ((i), ())"
        assert len(DialectConnection(con).execute(sets).fetchall()) == 5
    finally:
        locale.setlocale(category, old)


# The text of the statements: no server needed
@pytest.mark.parametrize("dialect", ["sqlite", "mysql", "mariadb"])
@pytest.mark.parametrize("end", ["", " ", " x", " ()", " (f"])
def test_grouping_sets_without_sets(dialect, end):
    sql = "SELECT f FROM t GROUP BY GROUPING SETS" + end
    assert _core.sql_translate(dialect, sql, [], "").startswith("SELECT f FROM t")


# A UNION of one SELECT per set, but one SELECT where the statement names a temporary table of the R package: MySQL
# refuses to read one twice.
def test_grouping_sets_of_mysql_on_a_temporary_table():
    sql = ('SELECT f, g, CAST(GROUPING(f, g) AS INTEGER) AS gid, SUM(w) AS s FROM (SELECT * FROM "%s") AS b WHERE w > 0 '
           "GROUP BY GROUPING SETS ((f), (f, g)) ORDER BY gid")
    assert _core.sql_translate("mysql", sql % "xtx_table", [], "").count("xtx_table") == 2
    out = _core.sql_translate("mysql", sql % "xtx_mat_0000000a1b", [], "")
    assert out.count("xtx_mat_") == 1
    assert "WHEN 0 THEN 1 WHEN 1 THEN 0 END AS gid" in out
    assert out.endswith("WHERE w > 0 GROUP BY xtx_set.i, CASE WHEN xtx_set.i IN (0, 1) THEN f END, "
                        "CASE WHEN xtx_set.i IN (1) THEN g END ORDER BY gid")


@pytest.mark.parametrize("dialect", ["postgres", "sqlite", "mysql", "mariadb", "spark", "trino", "bigquery"])
def test_strings_and_names_are_quoted(dialect):
    sql = _core.sql_translate(dialect, """SELECT s."a""b`" AS k FROM "sch"."Tab" AS s WHERE s.f = 'it''s \\'""", [], "")
    back = dialect in ("mysql", "mariadb", "spark", "bigquery")
    assert ("`sch`.`Tab`" if back else '"sch"."Tab"') in sql
    assert {"bigquery": '`a"b\\``'}.get(dialect, '`a"b```' if back else '"a""b`"') in sql
    mysql = "_utf8mb4 X'69742773205C'"  # (whatever sql_mode says of backslashes)
    text = {"mysql": mysql, "mariadb": mysql, "postgres": "E'it''s \\\\'", "spark": "'it\\'s \\\\'",
            "bigquery": "'it\\'s \\\\'"}
    assert sql.endswith(text.get(dialect, "'it''s \\'"))


@pytest.mark.parametrize("dialect, end", [
    ("postgres", """CAST(('new level: ' || s."k") AS DOUBLE PRECISION)"""), ("mysql", "EXP(1001)"),
    ("sqlite", """json_extract('{}', 'new level: ' || s."k")"""), ("mariadb", "EXP(1001)"),
    ("spark", "raise_error(concat('new level: ', s.`k`))"), ("trino", """fail(concat('new level: ', s."k"))"""),
    ("bigquery", "ERROR(CONCAT('new level: ', s.`k`))")])
def test_errors(dialect, end):
    assert _core.sql_translate(dialect, "SELECT error(concat('new level: ', s.k))", [], "") == "SELECT " + end


def test_duckdb_and_unknown_dialects():
    sql = "SELECT k,  SUM(x)  FROM b GROUP BY ALL"
    assert _core.sql_translate("duckdb", sql, [], "") == sql
    assert _core.sql_translate("sqlite", "SELECT 'open", [], "") == "SELECT 'open"
    with pytest.raises(ValueError, match="unknown SQL dialect"):
        _core.sql_translate("oracle", sql, [], "")


def test_percent_signs_reach_the_driver_of_sqlalchemy():
    sa = pytest.importorskip("sqlalchemy")
    sent = []

    class Cursor(sqlite3.Cursor):
        def execute(self, sql, *parameters):  # (pymysql and psycopg format the statement if there are parameters, even none)
            sent.append(parameters)
            return super().execute(sql, *parameters)

    class Connection(sqlite3.Connection):
        def cursor(self, factory=Cursor):
            return super().cursor(factory)

    raw = sqlite3.connect(":memory:", factory=Connection)
    raw.execute('CREATE TABLE t ("share_%" REAL, f TEXT)')
    raw.executemany("INSERT INTO t VALUES (?, ?)", [(1, "50%"), (2, "10%s"), (3, "50%")])
    raw.commit()
    con = sa.create_engine("sqlite://", creator=lambda: raw, poolclass=sa.pool.StaticPool).connect()
    sent.clear()
    D = model_matrix("~ `share_%` + f", con, materializer=M, materializer_params={"table": "t"})
    np.testing.assert_array_equal(D.crossprod(), [[3, 6, 2], [6, 14, 4], [2, 4, 2]])
    assert sent and not any(sent)


def test_the_text_of_a_statement_is_not_its_error(tmp_path):
    # (SQLAlchemy puts the statement in its message, and the statement has the messages of other errors)
    engine = pytest.importorskip("sqlalchemy").create_engine(f"sqlite:///{tmp_path / 'd.db'}")
    with engine.connect() as con:
        _create(con.exec_driver_sql, con.exec_driver_sql, "REAL INTEGER BOOLEAN TEXT".split(), '"', "?")
        D = _fit(con).rhs
        g = XtX.design_groups(D, "g")
        b, means = np.arange(float(D.p)), XtX.design_statistic(D.column("w"), "mean", by=g)
        for f in (D.crossprod, lambda: (D @ b).sum(), lambda: (D.column("w") - g @ means).sum()):
            con.connection.dbapi_connection.close()
            with pytest.raises(Exception, match="closed database"):
                f()
            con.rollback()


def _stand_in(module, name="Connection", **attributes):
    """A connection that a remote design recognises by the name of its class and module, without its driver."""
    return type(name, (), {"__module__": module, "cursor": lambda self: None, **attributes})()


@pytest.mark.parametrize("con", [
    _stand_in("pymssql._pymssql"),
    _stand_in("pyodbc", getinfo=lambda self, key: "Microsoft SQL Server"),
    _stand_in("sqlalchemy.engine.base", exec_driver_sql=None, dialect=type("mssql", (), {"name": "mssql"})),
], ids=["pymssql", "pyodbc", "sqlalchemy"])
def test_sql_server_is_not_supported(con):
    with pytest.raises(ValueError, match="do not support SQL Server"):
        model_matrix("~ x", con, materializer=M, materializer_params={"table": "t"})


def test_fuse(con):
    """Several operations as one statement."""
    D = _pair(con, "y ~ x + f + C(i)")[0].rhs
    y, w = D.column("y"), D.column("w")
    g = XtX.design_groups(D, "g")
    ops = {
        "xtx": lambda: D.crossprod(),
        "xty": lambda: D.T @ y,
        "xtwx": lambda: D.T @ (w[:, None] * D),
        "ss": lambda: (y * y).sum(),
        "max": lambda: y.max(),
        "cs": lambda: D.sum(axis=0),
        "g": lambda: XtX.design_statistic(D, "sum", by=g).values,
        "gw": lambda: XtX.design_statistic(D, "sum", by=g, weights=w).values,
    }
    n = len(D._log)
    z = XtX.design_fuse(**ops)
    assert len(D._log) - n <= 3
    assert len([q for q in D._log[n:] if "__xtx_a" in q]) >= 1
    for k, f in ops.items():
        np.testing.assert_allclose(np.asarray(z[k], dtype=float), np.asarray(f(), dtype=float), rtol=1e-9, atol=1e-9)


def test_comments_do_not_hide_sql_or_change_parentheses():
    with sqlite3.connect(":memory:") as con:
        for comment in ("-- ) /(\n", "/* ) / ( ( */"):
            sql = f"SELECT 1 {comment} + greatest(2) + 1 / 2"
            assert con.execute(_core.sql_translate("sqlite", sql, [], "")).fetchone() == (3.5,)
            assert not _core.sql_fusible(f"SELECT 1 AS x {comment} FROM t", True)
            assert _core.sql_volatile(f'SELECT "nextval" {comment} (\'seq\')', [])


def _with_text(column=None, value=None):
    """A table of SQLite with a text in one cell of a numeric column."""
    con = sqlite3.connect(":memory:")
    con.execute("""CREATE TABLE t (x REAL, "it's ""k" INTEGER, y REAL, w REAL, g INTEGER, f TEXT, d DATE)""")
    rows = [(i + 1.0, i % 4, (i * 7) % 5, 1 + i % 2, i % 3, "ab"[i % 2], "2024-01-01") for i in range(12)]
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("UPDATE t SET x = NULL WHERE rowid = 2")
    if column is not None:
        con.execute("""UPDATE t SET "%s" = ? WHERE rowid = 5""" % column.replace('"', '""'), [value])
    return con


NUMERIC_ROLES = {
    "crossprod": ("xk", lambda D: D.crossprod()),
    "weights": ("xkw", lambda D: D.T @ (D.column("w")[:, None] * D)),
    "response": ("xky", lambda D: D.T @ "y"),
    "scale": ("xkyw", lambda D: (D * D.column("w")).T @ D.column("y")),
    "mean": ("xkw", lambda D: D.mean(weights="w")),
    "groups": ("xkw", lambda D: XtX.design_statistic(D, "mean", by="g", weights="w").values),
    "groups of scaled rows": ("xkyw", lambda D: XtX.design_statistic(D.column("y") * D, "mean", by="g", weights="w").values),
    "grouping": ("xky", lambda D: XtX.design_groups(D, "g").T @ D.column("y")),
    "sum of a column": ("xky", lambda D: D.column("y").sum()),
    "values of a column": ("xky", lambda D: D.column("y").to_numpy()),
    "residuals": ("xky", lambda D: ((D.column("y") - D @ np.ones(D.p)) ** 2).sum()),
    "qr": ("xky", lambda D: XtX.qr(D).coef("y")),
    "reduce": ("xk", lambda D: XtX.design_reduce(D, lambda X: X.crossprod())),
}


@pytest.mark.parametrize("role", NUMERIC_ROLES)
def test_text_in_a_numeric_column_of_sqlite(role):
    # (a cell of an SQLite column has any type, and CAST reads 'NA' and '' as 0, and a date as its year)
    reads, f = NUMERIC_ROLES[role]
    names = {"k": """it's "k"""}

    def run(*text):
        return f(model_matrix("""~ x + `it's "k` + f""", _with_text(*text), materializer=M,
                              materializer_params={"table": "t"}))

    expected = run()
    for c in "xkyw":
        name = names.get(c, c)
        for value in ("NA", "", "2024-01-01"):
            if c in reads:
                with pytest.raises(ValueError) as e:
                    run(name, value)
                assert str(e.value).replace("''", "'") == (
                    f'Column `{name}` has the text "{value}" where a number is read: store NULL for a missing value.')
            else:
                np.testing.assert_array_equal(run(name, value), expected)
        np.testing.assert_array_equal(run(name, "5")[()], run(name, 5)[()])  # (SQLite stores this one as a number)


def test_text_in_a_row_that_a_design_of_sqlite_does_not_use():
    D = model_matrix("~ x", _with_text("x", "NA"), materializer=M, materializer_params={"table": "t"})
    assert D.filter(D.column("w") == 2).crossprod()[0, 0] == 5  # (rows 2, 4, ..., 12, but for the NULL of row 2)
    with pytest.raises(ValueError, match="Column `x` has the text"):
        D.filter(D.column("w") == 1).crossprod()


@pytest.mark.parametrize("dialect", ["sqlite", "postgres"])
def test_brackets_do_not_nest_with_the_number_of_columns(dialect):
    """The parser of SQLite has a stack of 100 before 3.46."""
    def depth(p):
        x = [f'CAST(s."x{i}" AS DOUBLE)' for i in range(p)]
        sql = "SELECT %s FROM (SELECT * FROM t) AS s WHERE %s" % (", ".join(f"SUM({v})" for v in x), " AND ".join(f"{v} > 0" for v in x))
        out = _core.sql_translate(dialect, sql, [f"x{i}" for i in range(p)], "n" * p)
        return max(np.cumsum([(c == "(") - (c == ")") for c in out]))

    assert depth(300) == depth(3)


def test_text_inside_an_expression_of_sqlite():
    """The check is at the operands: a value that the user compares with a text first is a number again."""
    D = model_matrix("~ w", _with_text("y", "NA"), materializer=M, materializer_params={"table": "t"})
    for sql in ("y * 2", "w - Y", "-y", "(y) / 2", 'exp("y")', "round(w + 1, y)", "y > 2", "2 >= y", "w + coalesce(y, 0)",
                "CAST(y AS REAL)", 's."y" * 2', '"s"."Y" + w', 'abs(s."y")', 's."y" > 2',
                'CASE WHEN s."w" > 0 THEN s."y" ELSE 0 END * 2', "CASE WHEN w > 0 THEN y END * 2", "CASE WHEN w > 0 THEN y * 2 END", "NULLIF(y, 'none') * 2"):
        for f in (lambda: D.T @ sql, lambda: D.T @ (D.column(sql)[:, None] * D)):
            with pytest.raises(ValueError, match='(?i)Column `y` has the text "NA"'):
                f()
    clean = model_matrix("~ w", _with_text("y", 0), materializer=M, materializer_params={"table": "t"})
    for sql, same in (("coalesce(NULLIF(y, 'NA'), 0) * 2", "y * 2"), ("CASE WHEN y <> 'NA' THEN y * 2 ELSE 0 END", "y * 2"),
                      ("length(f || y) * 0 + w", "w")):
        np.testing.assert_allclose(D.T @ sql, clean.T @ same, rtol=1e-14)


@pytest.mark.parametrize("column", ["f", "d"])
def test_a_text_or_date_column_is_not_a_response(column):
    D = model_matrix("~ x", _with_text(), materializer=M, materializer_params={"table": "t"})
    for f in (lambda: D.T @ column, lambda: D.T @ (D.column(column)[:, None] * D), lambda: D.mean(weights=column),
              lambda: XtX.design_groups(D, "g").T @ column, lambda: XtX.qr(D).coef(column)):
        with pytest.raises(ValueError, match=f"column `{column}` is not numeric"):
            f()
    assert XtX.design_reduce(D, lambda X, v: len(v), column) == 11  # (the inputs of a function have any type)
