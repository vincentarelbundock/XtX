"""Matrix algebra on the columns of a remote design: the results are those of numpy on the same rows, with the same
code."""

import datetime

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from formulaic import model_matrix

import XtX

duckdb = pytest.importorskip("duckdb")


def _data(n=500):
    r = np.random.default_rng(4)
    d = pd.DataFrame({"y": r.normal(size=n), "x": r.normal(size=n), "w": r.uniform(0.5, 2, n),
                      "m": r.normal(size=n), "f": r.choice(["a", "b", "c"], n), "firm": r.integers(0, 20, n),
                      "year": r.choice(["2001", "it's", "2003"], n)})
    d.loc[:3, "x"] = np.nan
    d.loc[7, "m"] = np.nan
    return d


@pytest.fixture(scope="module")
def pair():
    """(design, name -> column) on DuckDB and in memory."""
    d = _data()
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT * FROM d")
    # (a missing value is NULL in the table, NaN in memory)
    con.execute("UPDATE d SET m = NULL WHERE isnan(m)")
    con.execute("UPDATE d SET x = NULL WHERE isnan(x)")
    R = design_matrix("y ~ x * f", con, table="d")
    D = design_matrix("y ~ x * f", d)
    k = d[d["x"].notna()]
    yield (R, R.column, lambda v: v), (D, lambda v: k[v].to_numpy(), lambda v: k[v])
    con.close()


def _both(pair, f):
    """f(design, column, groups) on both."""
    out = []
    for D, col, key in pair:
        v = f(D, col, lambda name, D=D, key=key: XtX.design_groups(D, key(name)))
        out.append(np.sort(np.asarray(v), axis=0) if isinstance(v, XtX.RemoteColumn) else v)
        if len(out) == 2 and np.shape(out[1])[:1] == (D.shape[0],):
            out[1] = np.sort(np.asarray(out[1]), axis=0)
    np.testing.assert_allclose(np.asarray(out[0]), np.asarray(out[1]), atol=1e-9)
    assert np.shape(out[0]) == np.shape(out[1])


def _Z(col):
    return XtX.column_stack([col("y"), col("x"), col("w")])


@pytest.mark.parametrize("f", [
    lambda D, col, g: _Z(col).T @ _Z(col),
    lambda D, col, g: _Z(col).T @ (col("w")[:, None] * _Z(col)[:, :2]),
    lambda D, col, g: _Z(col).T @ col("w"),
    lambda D, col, g: _Z(col).T @ D,
    lambda D, col, g: D.T @ _Z(col),
    lambda D, col, g: _Z(col).T @ (D * col("w")),
    lambda D, col, g: col("y") @ col("w"),
    lambda D, col, g: col("y") @ _Z(col),
    lambda D, col, g: col("y") @ D,
    lambda D, col, g: _Z(col) @ np.array([1, -0.5, 2]),
    lambda D, col, g: _Z(col) @ np.array([[1, 0], [-0.5, 1], [2, 3]]),
    lambda D, col, g: _Z(col).sum(axis=0),
    lambda D, col, g: _Z(col).mean(axis=0),
    lambda D, col, g: XtX.column_stack([D, _Z(col), col("w")]).T @ XtX.column_stack([col("y"), D]),
    lambda D, col, g: XtX.column_stack([D * col("w"), col("w")]).sum(axis=0),
    lambda D, col, g: XtX.column_stack([col("y"), col("m")]).T @ XtX.column_stack([col("y"), col("m")]),
    lambda D, col, g: _Z(col).T @ col("m"),
    lambda D, col, g: _Z(col).T @ XtX.column_stack([col("w") > 1, col("x") < 0]),
    lambda D, col, g: g("year") @ np.array([1.0, np.nan, 3.0]),
    lambda D, col, g: g("firm") @ np.arange(40.0).reshape(20, 2),
    lambda D, col, g: (D - g("year") @ (g("year").T @ D)).sum(axis=0),
    lambda D, col, g: (g("year") @ (g("year").T @ D) - D).sum(axis=0),
    lambda D, col, g: (D + g("year") @ (g("year").T @ D)).T @ col("y"),
])
def test_same_code_same_result(pair, f):
    _both(pair, f)


def _two_way(D, col, groups):
    """Two-way fixed effects with errors clustered by firm, from public operations only."""
    g, h = groups("firm"), groups("year")
    w = col("w")[:, None]
    a, b = g.T @ col("w"), h.T @ col("w")
    Z = XtX.column_stack([col("y"), col("x"), col("w") * col("x") ** 2])
    for _ in range(8):
        Z = Z - g @ ((g.T @ (w * Z)) / a[:, None])
        Z = Z - h @ ((h.T @ (w * Z)) / b[:, None])
    A = Z.T @ (w * Z)
    beta = np.linalg.solve(A[1:, 1:], A[1:, 0])
    e = Z @ np.r_[1, -beta]
    S = g.T @ ((w * e[:, None]) * Z[:, 1:])
    B = np.linalg.inv(A[1:, 1:])
    return np.r_[beta, np.sqrt(np.diag(B @ S.T @ S @ B))]


def test_two_way_fixed_effects(pair):
    _both(pair, _two_way)
    est = _two_way(pair[0][0], pair[0][1], lambda k: XtX.design_groups(pair[0][0], k))
    d = _data().dropna(subset=["x"])
    X = np.column_stack([d["x"], d["w"] * d["x"] ** 2, pd.get_dummies(d["firm"]), pd.get_dummies(d["year"])[["2001", "2003"]]])
    X = X.astype(float)
    w = d["w"].to_numpy()
    b = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * d["y"].to_numpy()))
    e = d["y"].to_numpy() - X @ b
    S = pd.DataFrame(X * (w * e)[:, None]).groupby(d["firm"].to_numpy()).sum().to_numpy()
    B = np.linalg.inv(X.T @ (w[:, None] * X))
    se = np.sqrt(np.diag(B @ S.T @ S @ B))
    np.testing.assert_allclose(est, np.r_[b[:2], se[:2]], rtol=1e-6)


def test_products_are_one_query_and_columns_none(pair):
    D, col, _ = pair[0]
    Z = _Z(col)
    assert D.p > 0  # (read the factor levels before counting)
    n = len(D._log)
    V = XtX.column_stack([D - Z @ np.ones((3, D.p)), Z]) @ np.eye(D.p + 3)
    assert isinstance(V, XtX.RemoteColumn) and len(D._log) == n
    V.T @ V
    assert len(D._log) == n + 1


def test_no_row_and_vectors(pair):
    D, col, _ = pair[0]
    F = D.filter(D.column("x") > 1e6)
    Z = XtX.column_stack([F.column("y"), F.column("x")])
    assert (Z.T @ Z).tolist() == [[0, 0], [0, 0]]
    y = col("y")
    assert y.T is y and Z.T.T is Z and Z.T.shape == (2, 0)
    assert y[:, None].shape == (D.n, 1)


@pytest.mark.parametrize("key", ["BIGINT", "DOUBLE", "VARCHAR", "BOOLEAN", "DATE", "TIMESTAMP", "HUGEINT",
                                 "DECIMAL(20,2)", "ENUM"])
def test_values_by_group_for_each_type_of_key(key):
    con = duckdb.connect()
    con.execute("CREATE TYPE e AS ENUM ('b', 'a')")
    expr = {"VARCHAR": "'k' || (i % 2)", "ENUM": "CASE WHEN i % 2 = 0 THEN 'b' ELSE 'a' END::e",
            "BOOLEAN": "i % 2 = 0", "DATE": "DATE '2020-01-01' + CAST(i % 2 AS INTEGER)",
            "TIMESTAMP": "TIMESTAMP '2020-01-01 10:00:00.5' + INTERVAL 1 DAY * (i % 2)"}.get(
                key, f"CAST(i % 2 + 0.5 AS {key})")
    con.execute(f"CREATE TABLE t AS SELECT i, CAST(i AS DOUBLE) AS x, {expr} AS k FROM range(10) r(i)")
    D = design_matrix("~ x", con, table="t")
    g = XtX.design_groups(D, "k")
    f = (g @ (g.T @ D.column("x"))).to_frame(keep=["i"], nm="s").sort_values("i")
    np.testing.assert_allclose(f["s"], np.where(f["i"] % 2 == 0, 20.0, 25.0))


def test_a_relation_and_parquet_files(tmp_path):
    d = _data().dropna(subset=["x"])
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT * FROM d")
    con.execute(f"COPY d TO '{tmp_path / 'd.parquet'}'")
    D = XtX.design_groups(design_matrix("~ x + f", d), d["firm"])
    want = np.sort(D @ (D.T @ D.design), axis=0)
    M = {"materializer": XtX.FormulaicMaterializer}
    for data in (con.table("d"), con.sql("SELECT * FROM d WHERE x > -100"), str(tmp_path / "d.parquet")):
        g = XtX.design_groups(model_matrix("~ x + f", data, **M), "firm")
        got = g @ (g.T @ g.design)
        np.testing.assert_allclose(np.sort(np.asarray(got), axis=0), want, atol=1e-9)


def test_literals_of_other_databases():
    from XtX._remote_groups import _literal

    assert [_literal(v) for v in (True, np.int64(3), "it's", datetime.date(2020, 1, 2))] == [
        "TRUE", "3", "'it''s'", "CAST('2020-01-02' AS DATE)"]
    assert _literal(pd.Timestamp("2020-01-02")) == "CAST('2020-01-02 00:00:00' AS TIMESTAMP)"


@pytest.mark.parametrize("f, error", [
    (lambda D, Z: Z @ Z, "Z.T @ X"),
    (lambda D, Z: Z @ np.ones(2), "matmul"),
    (lambda D, Z: Z @ np.array([1, np.nan, 1]), "finite"),
    (lambda D, Z: Z.T @ np.ones(D.n), "no order"),
    (lambda D, Z: Z @ D, "Z.T @ D"),
    (lambda D, Z: D - Z, "columns"),
    (lambda D, Z: D - 1, "columns of that design"),
    (lambda D, Z: XtX.column_stack([Z, np.ones(D.n)]), "one remote design"),
    (lambda D, Z: XtX.column_stack([Z, D.filter(D.column("x") > 0)]), "different remote designs"),
    (lambda D, Z: Z.T @ D.filter(D.column("x") > 0), "another remote design"),
])
def test_errors(pair, f, error):
    D, col, _ = pair[0]
    with pytest.raises((TypeError, ValueError, NotImplementedError), match=error):
        f(D, _Z(col))


def test_arrays_and_designs_in_memory(pair):
    D, X = pair[1][0], np.asarray(pair[1][0])
    M = np.random.default_rng(1).normal(size=X.shape)
    for got, want in ((D - M, X - M), (M - D, M - X), (D + M, X + M), (2.0 * D - M, 2 * X - M),
                      (D[:, 1:3] - M[:, 1:3], X[:, 1:3] - M[:, 1:3]), (D - M[:, :1], X - M[:, :1])):
        assert isinstance(got, np.ndarray)
        np.testing.assert_allclose(got, want)
    for bad in (M[:5], M[:, 0], np.float64(1)):
        with pytest.raises((TypeError, ValueError)):
            D - bad
    np.testing.assert_array_equal(XtX.column_stack([D, M]), np.column_stack([X, M]))
    g = XtX.design_groups(D, _data().dropna(subset=["x"])["firm"])
    assert g.counts.tolist() == np.bincount(g.codes - 1).tolist()
