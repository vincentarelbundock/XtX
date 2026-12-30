"""Group means and sample deviations feed a single lookup for standardization."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest

import XtX


def _check(d, g, x, codes, remote=False):
    mean = np.empty_like(x)
    sd = np.empty_like(x)
    for key in np.unique(codes):
        take = codes == key
        mean[take] = x[take].mean(axis=0)
        sd[take] = x[take].std(axis=0, ddof=1)
    for center in (True, False):
        start = len(d._log) if remote else 0
        with XtX.design_fuse() as out:
            s = XtX.design_statistic(d, "sd", g)
            if center:
                m = XtX.design_statistic(x=d, stat="mean", by=g)
                y = (d - g @ m) / (g @ s.values)
            else:
                y = d / (g @ s)
            out.output(gram=y.T @ y, groups=g.G)
        if remote:
            assert len(d._log) == start + 1
            assert d._log[-1].count("GROUP BY") == 1
            assert d._log[-1].count("LEFT JOIN") == 1
        assert out["groups"] == len(np.unique(codes))
        expected = ((x - mean) if center else x) / sd
        np.testing.assert_allclose(out["gram"], expected.T @ expected, atol=1e-9)


def test_local():
    x = np.random.default_rng(54).normal(size=(100, 3))
    codes = np.arange(len(x)) % 6
    d = XtX.from_array(x)
    _check(d, XtX.design_groups(d, codes), x, codes)


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
def test_remote(engine):
    model_matrix = pytest.importorskip("formulaic").model_matrix
    db = sqlite3 if engine == "sqlite" else pytest.importorskip("duckdb")
    with closing(db.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(g INTEGER, x DOUBLE, y DOUBLE)")
        x = np.random.default_rng(54).normal(size=(100, 2))
        codes = np.arange(len(x)) % 6
        con.executemany("INSERT INTO d VALUES (?, ?, ?)", np.column_stack((codes, x)).tolist())
        con.execute("INSERT INTO d VALUES (NULL, NULL, 1)")
        d = model_matrix("~0+x+y", con, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "d"})
        g = XtX.design_groups(d, "g")
        if engine == "sqlite":
            assert g.G == 6
        _check(d, g, x, codes, True)


@pytest.mark.parametrize("stat", ["sd", "max", "mean"])
@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("remote", [False, True])
def test_any_statistic_of_each_column(stat, columns, remote):
    pd = pytest.importorskip("pandas")
    model_matrix = pytest.importorskip("formulaic").model_matrix
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"g": np.arange(60) % 5, "x": rng.uniform(1, 2, 60), "z": rng.uniform(3, 4, 60)})
    if remote:
        con = pytest.importorskip("duckdb").connect()
        con.register("d", d)
    formula = "~0+x" + "+z" * (columns - 1)
    D = model_matrix(formula, con.table("d") if remote else d, materializer=XtX.FormulaicMaterializer)
    g = XtX.design_groups(D, "g")
    with XtX.design_fuse() as out:
        Z = D / (g @ XtX.design_statistic(D, stat, by=g))
        out.output(gram=Z.T @ Z, sums=g.T @ Z)
    x = d[["x", "z"][:columns]]
    z = x / x.groupby(d["g"]).transform("std" if stat == "sd" else stat)
    np.testing.assert_allclose(out["gram"], z.T @ z)
    np.testing.assert_allclose(np.asarray(out["sums"]), z.groupby(d["g"]).sum())


def test_unrelated_lookups_stay_separate():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 3 AS g, i % 5 AS h, i AS x FROM range(100) t(i)")
        d = model_matrix("~0+x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        with XtX.design_fuse() as out:
            m = XtX.design_statistic(d, "mean", by=g)
            s = XtX.design_statistic(d, "sd", by=h)
            z = (d - g @ m) / (h @ s)
            out.output(gram=z.T @ z)
        assert d._log[-1].count("GROUP BY") == 2
        x = np.arange(100)
        y = np.array([(i - x[x % 3 == i % 3].mean()) / x[x % 5 == i % 5].std(ddof=1) for i in x])
        np.testing.assert_allclose(out["gram"], [[y @ y]])


@pytest.mark.parametrize("singleton", [True, False])
def test_standardize_singletons_and_constants(singleton):
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(g INTEGER, x DOUBLE, y DOUBLE)")
        con.execute("INSERT INTO d VALUES (0, 2, 1), (0, 2, 3), (1, 3, 4), (1, 3, 5)")
        if singleton:
            con.execute("INSERT INTO d VALUES (2, 3, 2)")
        d = model_matrix("~0+x+y", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g = XtX.design_groups(d, "g")
        with XtX.design_fuse() as out:
            m = XtX.design_statistic(d, "mean", by=g)
            s = XtX.design_statistic(d, "sd", by=g)
            z = (d - g @ m) / (g @ s)
            out.output(gram=z.T @ z)
        expected = [[np.nan, np.nan], [np.nan, np.nan if singleton else 2]]
        np.testing.assert_allclose(out["gram"], expected)
