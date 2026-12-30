"""Stable reductions on matrices, lazy remote columns and groups."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix

stat = XtX.design_statistic


@pytest.fixture(params=["local", "duckdb", "sqlite"])
def sample(request):
    df = pd.DataFrame({"x": 1e12 + np.array([0., 2., 7., 3., 7., 5.]),
                       "y": [1., 2., 2., np.nan, 3., 7.],
                       "w": [3, 1, 2, 0, 0, 1], "g": ["b", "b", "a", "b", "a", "c"]})
    con = None
    if request.param == "local":
        D = design_matrix("~ x", df)
        key, y, w = df.g, df.y.to_numpy(), df.w
    else:
        if request.param == "sqlite":
            con = sqlite3.connect(":memory:")
            df.to_sql("d", con, index=False)
        else:
            con = pytest.importorskip("duckdb").connect()
            con.execute("CREATE TABLE d AS SELECT * FROM df")
        D = design_matrix("~ x", con, table="d")
        key, y, w = "g", D.column("y"), D.column("w")
    yield D, XtX.design_groups(D, key), y, w
    if con is not None:
        con.close()


def test_reductions(sample):
    D, g, y, w = sample
    np.testing.assert_allclose(stat(D, "var"), [0., np.var([0., 2., 7., 3., 7., 5.], ddof=1)])
    np.testing.assert_allclose(stat(D, "sd", by=g), [[0., 0.], [0., np.std([0., 2., 3.], ddof=1)], [np.nan]*2])
    np.testing.assert_allclose(stat(D, "var", by=g, weights=w), [[0., 0.], [0., 1.], [np.nan]*2])
    np.testing.assert_allclose(stat(D, "varying", by=g), [False, True])
    np.testing.assert_allclose(stat(y, "varying", by=g), [True])
    np.testing.assert_allclose(stat(y, "nobs", by=g), [[2], [2], [1]])
    np.testing.assert_allclose(stat(y, "sd", by=g, weights=w), [[0.], [.5], [np.nan]])
    np.testing.assert_allclose(stat(y, "min", by=g), [[2.], [np.nan], [7.]])
    np.testing.assert_allclose(stat(y, "max", by=g), [[3.], [np.nan], [7.]])
    np.testing.assert_allclose(stat(y, "nobs"), [5])
    np.testing.assert_allclose(stat(y, "var"), [np.nan])
    with pytest.raises(ValueError, match="weights"):
        stat(D, "max", weights=w)
    with pytest.raises(ValueError, match="weights"):
        stat(D, "var", weights=y)


def test_empty_and_scaled():
    empty = np.empty((0, 2))
    for name in ("var", "sd", "min", "max", "varying"):
        assert np.isnan(stat(empty, name)).all()
    np.testing.assert_equal(stat(empty, "nobs"), [0, 0])
    x = XtX.from_array([[1., 2.], [4., 3.], [1., 7.]])
    np.testing.assert_allclose(stat(x[:, [1]], "var"), np.var([2., 3., 7.], ddof=1))
    for w in ([1, 0, -1], [1, 0, .5], [2, np.inf, 1]):
        with pytest.raises(ValueError, match="weights"):
            stat(x, "sd", weights=w)


def test_lazy_group_lookup():
    with pytest.importorskip("duckdb").connect() as con:
        con.execute("CREATE TABLE d AS SELECT i::DOUBLE AS x, i % 2 AS g FROM range(8) t(i)")
        D = design_matrix("~ x", con, table="d")
        g = XtX.design_groups(D, "g", lazy=True)
        start = len(D._log)
        sd = stat(D, "sd", by=g)
        assert len(D._log) == start
        gram = (g @ sd).T @ (g @ sd)
        np.testing.assert_allclose(gram, np.diag([0., 8 * np.var([0., 2., 4., 6.], ddof=1)]))
        assert len(D._log) == start + 1
        np.testing.assert_equal(stat(D, "max", by="g").index, [0, 1])


def test_weights_and_missing_keys():
    with pytest.importorskip("duckdb").connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1., 1), (2., NULL)) t(x, k)")
        D = design_matrix("~ x", con, table="d")
        for weight in ("-1", "0.25", "NULL::DOUBLE", "'Infinity'::DOUBLE"):
            with pytest.raises(ValueError, match="weights"):
                stat(D, "var", weights=weight)
        assert np.isnan(stat(D, "sd", weights="0")).all()
        with pytest.raises(ValueError, match="missing values"):
            stat(D, "varying", by=XtX.design_groups(D, "k"))


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
@pytest.mark.parametrize("missing", [None, np.nan])
@pytest.mark.parametrize("name", ["sum", "mean", "nobs", "min", "max", "var", "sd", "varying"])
def test_missing_key_is_an_error(engine, missing, name):
    """The same error, which names the variable, of a result that is read and of one that a join or a product reads."""
    con = sqlite3.connect(":memory:") if engine == "sqlite" else pytest.importorskip("duckdb").connect()
    try:
        con.execute("CREATE TABLE d(x DOUBLE, k DOUBLE)")
        con.execute("INSERT INTO d VALUES (1, 1), (2, 1), (3, 2)")
        con.execute("INSERT INTO d VALUES (4, ?)", [missing])
        D = design_matrix("~ x", con, table="d")
        for lazy in (None, True):
            with pytest.raises(ValueError, match="missing values"):
                np.asarray(stat(D, name, by=XtX.design_groups(D, "k", lazy=lazy)))
        if name == "varying":
            return
        g = XtX.design_groups(D, "k", lazy=True)
        with pytest.raises(ValueError, match="grouping variable `k` has missing values"):
            np.asarray((g @ stat(D, name, by=g)).sum(axis=0))
        g = XtX.design_groups(D, "k", lazy=True)
        with pytest.raises(ValueError, match="grouping variable `k` has missing values"), XtX.design_fuse() as out:
            s = stat(D, name, by=g).values
            out.output(gram=s.T @ s)
    finally:
        con.close()


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
def test_repeated_column_means(engine):
    con = sqlite3.connect(":memory:") if engine == "sqlite" else pytest.importorskip("duckdb").connect()
    try:
        i = np.arange(75)
        x = np.column_stack([np.sin(i), np.cos(i)])
        keys = [i % 7, i % 4]
        con.execute("CREATE TABLE d(x DOUBLE, z DOUBLE, g INTEGER, h INTEGER)")
        con.executemany("INSERT INTO d VALUES (?, ?, ?, ?)", np.column_stack([x, *keys]).tolist())
        d = design_matrix("~ 0 + x + z", con, table="d")
        groups = [XtX.design_groups(d, name) for name in ("g", "h")]
        if engine == "sqlite":
            for g in groups:
                assert g.G > 0
        start = len(d._log)
        with XtX.design_fuse() as out:
            z = d
            for g in groups * 2:
                z = z - g @ stat(z, "mean", by=g)
            out.output(gram=z.T @ z)
        assert len(d._log) == start + 1
        for k in keys * 2:
            for level in np.unique(k):
                x[k == level] -= x[k == level].mean(axis=0)
        np.testing.assert_allclose(out["gram"], x.T @ x, atol=1e-11)

        z = d.column("x") + 2 * d.column("z")
        g = XtX.design_groups(d, "g", lazy=True)
        if engine == "sqlite":
            assert g.G == 7  # Non-DuckDB lookups validate keys before composing SQL.
        start = len(d._log)
        s = stat(z, "sum", by=g)
        assert len(d._log) == start
        expected = np.bincount(keys[0], weights=np.sin(i) + 2 * np.cos(i))
        np.testing.assert_allclose(s.values.T @ s.values, [[expected @ expected]])
        assert len(d._log) == start + 1

        np.testing.assert_allclose(stat(z, "sum", by="g").values[:, 0], expected)
        np.testing.assert_allclose(stat(z, "mean"), [(np.sin(i) + 2 * np.cos(i)).mean()])
        np.testing.assert_allclose(stat(z, "mean", by=groups[0], weights="h").values[:, 0],
                                   np.bincount(keys[0], weights=(np.sin(i) + 2 * np.cos(i)) * keys[1])
                                   / np.bincount(keys[0], weights=keys[1]))
    finally:
        con.close()
