"""Remote designs on databases other than DuckDB: the results are those of the same rows in memory.

SQLite always runs.  The others need a server, named by an environment variable:

    XTX_TEST_POSTGRES="host=localhost user=postgres"           (psycopg)
    XTX_TEST_MYSQL, XTX_TEST_MARIADB="mysql+pymysql://root@localhost:3306/test"  (SQLAlchemy)
    XTX_TEST_TRINO="8080"                                      (the port of a local server with the catalog "memory")
    XTX_TEST_SPARK=1                                           (a local session of pyspark)
"""

from __future__ import annotations

import os
import sqlite3

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX
from XtX import _core

M = XtX.FormulaicMaterializer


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
    run("DROP TABLE IF EXISTS xtx_d")
    run("CREATE TABLE xtx_d (%s)" % ", ".join(f"{quote}{c}{quote} {t}" for c, t in kinds.items()))
    many("INSERT INTO xtx_d VALUES (%s)" % ", ".join([mark] * len(kinds)), _rows(d))
    return d


def _sqlite():
    con = sqlite3.connect(":memory:")
    _create(con.execute, con.executemany, ("REAL", "INTEGER", "BOOLEAN", "TEXT"), '"', "?")
    return con


def _postgres():
    con = pytest.importorskip("psycopg").connect(os.environ["XTX_TEST_POSTGRES"], autocommit=True)
    _create(con.execute, con.cursor().executemany, ("DOUBLE PRECISION", "INTEGER", "BOOLEAN", "TEXT"), '"', "%s")
    return con


def _alchemy(variable):
    def make():
        con = pytest.importorskip("sqlalchemy").create_engine(os.environ[variable]).connect()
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
    session.createDataFrame(_rows(d), names).createOrReplaceTempView("xtx_d")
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
    r = model_matrix(formula, con, materializer=M, materializer_params={"table": "xtx_d"})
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
    np.testing.assert_allclose(R.crossprod(weights="w"), D.crossprod(weights=d["w"]), atol=1e-8)
    np.testing.assert_allclose(np.ravel(R.T @ r.lhs), D.T @ d["y"].to_numpy(), atol=1e-8)
    np.testing.assert_allclose(R.mean(), D.mean(), atol=1e-10)
    np.testing.assert_allclose(np.asarray(R.sum(weights="w")), np.asarray(D.sum(weights=d["w"])), atol=1e-8)
    a, b = XtX.design_statistic(R, "sum", by="g"), XtX.design_statistic(D, "sum", by=d["g"])
    np.testing.assert_allclose(a.values[np.argsort(a.index)], b.values[np.argsort(b.index)], atol=1e-8)
    e, u = r.lhs - R @ np.arange(p), d["y"].to_numpy() - D @ np.arange(p)
    np.testing.assert_allclose((e**2).sum(), (u**2).sum())
    np.testing.assert_allclose(R.crossprod(weights=e**2), D.crossprod(weights=u**2))


def test_factor_products(con):
    r, m = _pair(con, "y ~ f * g + C(i)")
    np.testing.assert_allclose(r.rhs.crossprod(), m.rhs.crossprod())
    y = _data().loc[m.rhs.index, "y"].to_numpy()
    np.testing.assert_allclose(np.ravel(r.rhs.T @ r.lhs), m.rhs.T @ y, atol=1e-9)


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
    assert np.isnan(R.crossprod(weights="x")).any()
    Z = XtX.column_stack([R.column("x"), R.column("w")])
    assert np.isnan(Z.T @ Z).tolist() == [[True, True], [True, False]]


def test_dot_and_unknown_tables(con):
    names = model_matrix("~ .", con, materializer=M, materializer_params={"table": "xtx_d"}).columns
    assert {"x", _big(con), "i"} <= set(names)
    with pytest.raises(Exception):
        model_matrix("~ x", con, materializer=M, materializer_params={"table": "xtx_nothing"})


def test_infinity_is_never_a_missing_value(con):
    with np.errstate(all="ignore"):
        try:
            R = model_matrix("~ np.log(i)", con, materializer=M, materializer_params={"table": "xtx_d"})
            XX = R.crossprod()
        except Exception:
            return  # a database without infinity
    assert R.shape[0] == len(_data())
    assert not np.isfinite(XX).all()


# The text of the statements: no server needed
@pytest.mark.parametrize("dialect", ["postgres", "sqlite", "mysql", "mariadb", "spark", "trino", "bigquery"])
def test_strings_and_names_are_quoted(dialect):
    sql = _core.sql_translate(dialect, """SELECT s."a""b`" AS k FROM "sch"."Tab" AS s WHERE s.f = 'it''s \\'""", [], "")
    back = dialect in ("mysql", "mariadb", "spark", "bigquery")
    assert ("`sch`.`Tab`" if back else '"sch"."Tab"') in sql
    assert {"bigquery": '`a"b\\``'}.get(dialect, '`a"b```' if back else '"a""b`"') in sql
    text = {"mysql": "'it''s \\\\'", "mariadb": "'it''s \\\\'", "spark": "'it\\'s \\\\'", "bigquery": "'it\\'s \\\\'"}
    assert sql.endswith(text.get(dialect, "'it''s \\'"))


def test_duckdb_and_unknown_dialects():
    sql = "SELECT k,  SUM(x)  FROM b GROUP BY ALL"
    assert _core.sql_translate("duckdb", sql, [], "") == sql
    assert _core.sql_translate("sqlite", "SELECT 'open", [], "") == "SELECT 'open"
    with pytest.raises(ValueError, match="unknown SQL dialect"):
        _core.sql_translate("oracle", sql, [], "")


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
        "xtwx": lambda: D.crossprod(weights=w),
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
