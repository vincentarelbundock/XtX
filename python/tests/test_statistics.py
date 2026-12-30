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


def _exact(v, f):
    """The variance and standard deviation of v with frequencies f in rational arithmetic, rounded once."""
    from fractions import Fraction
    from math import isqrt

    v = [Fraction(float(a)) for a in v]
    n = sum(map(int, f))
    m = sum(a * int(k) for a, k in zip(v, f)) / n
    s = sum(int(k) * (a - m) ** 2 for a, k in zip(v, f)) / (n - 1)
    root = Fraction(0)
    if s:
        shift = 2 ** (2 * max(0, 200 + (s.denominator.bit_length() - s.numerator.bit_length()) // 2))
        root = Fraction(isqrt(s.numerator * shift // s.denominator), isqrt(shift))
    try:
        return float(s), float(root)
    except OverflowError:
        return np.inf, float(root)


@pytest.mark.parametrize("name", ["plain", "offset", "adjacent", "first is far", "large", "small", "integers",
                                  "constant", "mixed"])
@pytest.mark.parametrize("weighted", [False, True])
def test_variance_against_exact_arithmetic(name, weighted):
    r = np.random.default_rng(4)
    n, G = 5000, 7
    z = r.normal(size=n)
    x = {"plain": z, "offset": 1e12 + z, "adjacent": 2.0**53 + 2 * r.integers(0, 2, n),
         "first is far": np.where(np.arange(n) < 20, 1e8, 0) + z, "large": 1e160 * z, "small": 1e-170 * z,
         "integers": r.integers(-3, 4, n).astype(float), "constant": np.full(n, 0.1),
         "mixed": z * 10.0 ** r.integers(-12, 12, n)}[name]
    g = r.integers(0, G, n)
    w = r.integers(0, 4, n) if weighted else np.ones(n, dtype=int)
    for by in (None, g):
        var, sd = (XtX.design_statistic(np.column_stack([x, x[::-1]]), s, by=by, weights=w if weighted else None)
                   for s in ("var", "sd"))
        var, sd = np.asarray(var).reshape(-1, 2), np.asarray(sd).reshape(-1, 2)
        for k in range(len(var)):
            keep = np.ones(n, dtype=bool) if by is None else g == k
            v, s = _exact(x[keep], w[keep])
            np.testing.assert_allclose(var[k, 0], v, rtol=4e-16, atol=5e-324)
            np.testing.assert_allclose(sd[k, 0], s, rtol=4e-16)


def test_statistics_do_not_depend_on_the_blocks():
    from XtX import _core

    r = np.random.default_rng(5)
    x = np.asfortranarray(1e9 + r.normal(size=(1000, 2)))
    x[3, 1] = np.nan
    g = r.integers(1, 5, 1000).astype(np.int32)
    for stat in ("min", "max", "varying", "nobs", "var", "sd"):
        got = []
        for step in (1000, 7, 1):
            state, out = _core.stat_new(stat, 5, 2), None
            while out is None:
                for i in range(0, 1000, step):
                    _core.stat_add(state, min(step, 1000 - i), g[i:i + step], x[i:i + step], None)
                out = _core.stat_next(state)
            got.append(out)
        np.testing.assert_array_equal(got[0], got[1])
        np.testing.assert_array_equal(got[0], got[2])
        assert (got[0][4] == 0).all() if stat == "nobs" else np.isnan(got[0][4]).all()  # (no row)
    with pytest.raises(RuntimeError, match="group index"):
        _core.stat_add(_core.stat_new("var", 3, 2), 1000, g, x, None)


def test_statistics_of_special_values():
    x = np.array([0.0, -0.0, 1.0, np.inf, 2.0, np.nan, -np.inf, 5.0, 5.0, 3.0, 1.5e308, -1.5e308])
    g = np.array([0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 6])
    na, inf = np.nan, np.inf
    want = {"min": [0, 1, na, -inf, 5, 3, -1.5e308], "max": [0, inf, na, -inf, 5, 3, 1.5e308],
            "nobs": [2, 2, 1, 1, 2, 1, 2], "var": [0, na, na, na, 0, na, inf], "sd": [0, na, na, na, 0, na, inf]}
    for stat, v in want.items():
        got = np.asarray(XtX.design_statistic(x, stat, by=g))[:, 0]
        np.testing.assert_array_equal(got, v)
        if stat in ("min", "max"):
            assert not np.signbit(got[0])  # (the first of 0 and -0)
            assert np.signbit(np.asarray(XtX.design_statistic(-x, stat, by=g))[0, 0])


@pytest.mark.parametrize("weights", [None, [1, 1, 1], [2, 3, 1]])
def test_sd_out_of_range_does_not_depend_on_the_order(weights):
    v, w = np.array([0, 1e308, 1e308]), np.array([1, 1, 1] if weights is None else weights)
    n, s = w.sum(), w[1:].sum()
    expected = 1e308 * np.sqrt((n * s - s * s) / (n * (n - 1)))
    for o in ([0, 1, 2], [2, 1, 0], [1, 0, 2]):
        D = design_matrix("~ 0 + v", pd.DataFrame({"v": v[o]}))
        got = XtX.design_statistic(D, "sd", weights=None if weights is None else w[o].astype(float))
        np.testing.assert_allclose(np.ravel(got), expected, rtol=1e-15)
