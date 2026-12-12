"""Remote designs on columns with hostile names: a column name is always a quoted identifier, never SQL (kata hpmx)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core

duckdb = pytest.importorskip("duckdb")


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def test_embedded_nul_is_refused(con):
    # a C string ends at the NUL: "a\0b" would be quoted as a, another column
    with pytest.raises(ValueError, match="null character"):
        _core.sql_quote(None, ["a\0b"])
    d = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 3.0, 2.0, 5.0], "a": [9.0, 9.0, 9.0, 9.0]})
    con.register("d", d)
    con.execute('CREATE TABLE t AS SELECT *, x * 2 AS "a\0b" FROM d')
    D = XtX.design_matrix("y ~ x", con, table="t")
    with pytest.raises(ValueError, match="null character"):
        D.crossprod(weights="a\0b")
    # (refused before DuckDB sees them: its parser would end the SQL at the NUL)
    for kw in ({"sql": "SELECT * FROM t\0 WHERE x > 2"}, {"table": "t\0x"}):
        with pytest.raises(ValueError, match="null character"):
            XtX.design_matrix("y ~ x", con, **kw)
    for f in (lambda: D.column("x\0 + 1"), lambda: XtX.design_statistic(D, "sum", by="x\0"),
              lambda: D.T @ "y\0", lambda: XtX.design_moments(D, "y\0")):
        with pytest.raises(ValueError, match="null character"):
            f()
    with pytest.raises(ValueError, match="null character"):
        XtX.design_matrix("y ~ x", "a\0.parquet")


# names that are SQL, quotes, keywords, spaces, unicode, or the aliases of internal columns
HOSTILE = {"a": 'a"b', "s": "x;DROP TABLE t;--", "sp": "my col", "k": "select", "u": "é", "c0": "__xtx_c0",
           "y1": "__xtx_y1", "m0": "__xtx_m0", "gs": "__xtx_gs", "n": "__xtx_n"}


def _hostile(n=60, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"y": rng.normal(size=n)})
    for v in HOSTILE.values():
        d[v] = rng.normal(size=n)
    d["__xtx_g"] = rng.integers(1, 4, size=n)
    d["__xtx_w"] = rng.uniform(0.5, 2.0, size=n)
    d['f"ac'] = rng.choice(["p", "q'", 'r"'], size=n)
    d["a`b"] = rng.normal(size=n)  # (in the table only: formulaic has no escape for a backtick)
    return d


def _bq(x):
    return "`" + x + "`"


FORMULA = ("y ~ " + " + ".join(_bq(v) for v in HOSTILE.values()) + ' + C(`f"ac`) + np.log(`__xtx_w`) + '
           "I(`my col` * 2) : `__xtx_n`")


@pytest.mark.parametrize("compress", ["auto", "always", "never"])
@pytest.mark.parametrize("table", ["t", 'we"ird;tab'])
def test_hostile_names_compute(con, compress, table):
    d = _hostile()
    con.register("d", d)
    con.execute('CREATE TABLE t AS SELECT * FROM d')
    con.execute('CREATE TABLE "we""ird;tab" AS SELECT * FROM d')
    M = XtX.design_matrix(FORMULA, d)
    D = XtX.design_matrix(FORMULA, con, table=table, compress=compress)
    assert D.columns == M.columns
    w, g, f = d["__xtx_w"].to_numpy(), d["__xtx_g"].to_numpy(), d['f"ac'].to_numpy()
    np.testing.assert_allclose(D.crossprod(), M.crossprod(), rtol=1e-10)
    np.testing.assert_allclose(D.crossprod(weights="__xtx_w"), M.crossprod(weights=w), rtol=1e-10)
    np.testing.assert_allclose(D.mean(weights="__xtx_w"), M.mean(weights=w), rtol=1e-10)
    for by, key in (("__xtx_g", g), ('f"ac', f)):
        np.testing.assert_allclose(np.asarray(XtX.design_statistic(D, "mean", by=by, weights="__xtx_w")),
                                   np.asarray(XtX.design_statistic(M, "mean", by=key, weights=w)), rtol=1e-10)
    for z in ("__xtx_y1", 'a"b', "x;DROP TABLE t;--"):
        a = XtX.design_moments(D, z, weights="__xtx_w")
        b = XtX.design_moments(M, d[z].to_numpy(), weights=w)
        np.testing.assert_allclose([a["tss"], *a["xty"]], [b["tss"], *b["xty"]], rtol=1e-10)
    np.testing.assert_allclose(np.sort(np.asarray(D.column("log(`my col` ** 2) + `a\"b`"))),
                               np.sort(np.log(d["my col"] ** 2) + d['a"b']), rtol=1e-12)
    b = np.linspace(-1, 1, D.shape[1])
    fr = (D @ b).to_frame(keep=["x;DROP TABLE t;--", "a`b", "__xtx_g"])
    assert list(fr.columns) == ["x;DROP TABLE t;--", "a`b", "__xtx_g", ".fitted"]
    ref = pd.DataFrame({"k": d["x;DROP TABLE t;--"], "v": np.asarray(M @ b)}).sort_values("k")
    np.testing.assert_allclose(fr.sort_values("x;DROP TABLE t;--")[".fitted"], ref["v"], rtol=1e-10)
    G = XtX.design_groups(D, "__xtx_g")
    np.testing.assert_allclose(np.asarray(G.T @ D.column("my col")), np.asarray(pd.Series(d["my col"]).groupby(g).sum()),
                               rtol=1e-12)
    # every table is still there: no name was run as SQL
    assert sorted(r[0] for r in con.execute("SHOW TABLES").fetchall()) == ["d", "t", 'we"ird;tab']


def test_node_names_never_shadow_data_columns(con):
    # D @ b and compute() add columns named __xtx_p<counter>_1, __xtx_f<counter>_1: a data column of that name was
    # read in their place (DuckDB reads the first of two columns of one name)
    from XtX import _remote_columns

    k = int(_remote_columns._stem("p")[7:], 16)
    rng = np.random.default_rng(5)
    cols = {"y": rng.normal(size=30), "x": rng.normal(size=30)}
    for j in range(k + 1, k + 41):
        cols["__xtx_p%08x_1" % j] = cols["__xtx_f%08x_1" % j] = np.full(30, 1e6)
        # (DuckDB matches names regardless of ASCII case)
        cols["__XTX_P%08X_1" % (j + 40)] = cols["__Xtx_f%08x_1" % (j + 40)] = np.full(30, 1e6)
    d = pd.DataFrame(cols)
    con.register("d", d)
    con.execute("CREATE TABLE t AS SELECT * FROM d")
    D = XtX.design_matrix("y ~ x", con, table="t")
    b = np.array([0.5, 2.0])
    fit = D @ b
    ref = 0.5 + 2.0 * d["x"].to_numpy()
    np.testing.assert_allclose(np.sort(np.asarray(fit)), np.sort(ref), rtol=1e-12)
    np.testing.assert_allclose(float((fit.compute() * 2).sum()), 2 * ref.sum(), rtol=1e-12)


def test_column_expression_starting_with_backticks(con):
    # "`my col` + 1" became " _xtx_bq0  + 1", which the parser rejects (indentation): it then ran as SQL and failed
    d = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "my col": [1.0, 3.0, 2.0, 5.0]})
    con.register("d", d)
    con.execute("CREATE TABLE t AS SELECT * FROM d")
    D = XtX.design_matrix("y ~ `my col`", con, table="t")
    # (translated, log is the natural log; as SQL text it would be DuckDB's base-10 log)
    np.testing.assert_allclose(np.sort(np.asarray(D.column("`my col` + log(`my col`)"))),
                               np.sort(d["my col"] + np.log(d["my col"])))
    np.testing.assert_allclose(np.sort(np.asarray(D.column("`my col`"))), np.sort(d["my col"]))
    M = XtX.design_matrix("y ~ `my col` + I(`my col` * 2)", d)
    np.testing.assert_allclose(XtX.design_matrix("y ~ `my col` + I(`my col` * 2)", con, table="t").crossprod(),
                               M.crossprod())


def test_lookup_on_one_side_only(con):
    # a backticked response column named log(x) made the predictor log(x) read that column
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"x": rng.uniform(1, 3, size=20), "log(x)": rng.normal(size=20)})
    con.register("d", d)
    con.execute("CREATE TABLE t AS SELECT * FROM d")
    for fo in ("`log(x)` ~ np.log(x)", "`log(x)` ~ log(x)"):
        D = XtX.design_matrix(fo, con, table="t")
        X = np.column_stack([np.ones(20), np.log(d["x"])])
        np.testing.assert_allclose(D.crossprod(), X.T @ X, rtol=1e-12)
    D = XtX.design_matrix("y ~ `log(x)`", con, sql='SELECT *, 1.0 AS y FROM t')
    X = np.column_stack([np.ones(20), d["log(x)"]])
    np.testing.assert_allclose(D.crossprod(), X.T @ X, rtol=1e-12)


def test_compression_keys_are_the_columns_read(con):
    # a backticked column named "x + 1" was reparsed as Python: the compression keys were x
    from XtX import _remote_compress

    rng = np.random.default_rng(4)
    d = pd.DataFrame({"y": rng.normal(size=200), "x": rng.integers(0, 3, size=200).astype(float),
                      "x + 1": rng.integers(0, 4, size=200).astype(float), "f": rng.choice(["a", "b"], size=200)})
    con.register("d", d)
    con.execute("CREATE TABLE t AS SELECT * FROM d")
    fo = "y ~ `x + 1` * f + np.log(`x + 1` + x + 1)"
    D = XtX.design_matrix(fo, con, table="t", compress="always")
    assert _remote_compress._keys(D) == ["x + 1", "f", "x"]
    M = XtX.design_matrix(fo, d)
    np.testing.assert_allclose(D.crossprod(), M.crossprod(), rtol=1e-10)
    np.testing.assert_allclose(D.T @ "y", M.T @ d["y"].to_numpy(), rtol=1e-10)
