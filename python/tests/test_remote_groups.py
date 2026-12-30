"""Reusable remote groupings: design_groups(RemoteDesign, "column") (kata vkse)."""

import re
import sqlite3

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX

duckdb = pytest.importorskip("duckdb")


def _frame(n=300, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.normal(size=n),
        "f": rng.choice(["a", "b", "c"], size=n),
        "k": rng.integers(1, 4, size=n),
        "w": rng.uniform(0.5, 2.0, size=n),
        "g": rng.integers(0, 5, size=n),
        "s": rng.choice(["Zed", "alpha", "beta", "Bob"], size=n),
    })
    d.loc[rng.choice(n, 30, replace=False), "x"] = np.nan  # rows the design leaves out
    return d


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("SET threads = 1")  # (sums in a fixed order: the one-shot and reusable results are compared exactly)
    yield c
    c.close()


def _load(con, d, name="d"):
    con.register("__tmp", d)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM __tmp")
    con.unregister("__tmp")
    return con.execute(f"SELECT * FROM {name}").df()


def _same(a, b, rtol=1e-12):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    scale = max(np.nanmax(np.abs(b)) if np.isfinite(b).any() else 0.0, 1e-300)
    assert np.nanmax(np.abs(a - b), initial=0.0) <= rtol * scale


def test_levels_counts_and_one_query(con):
    df = _load(con, _frame())
    D = design_matrix("y ~ f + x", con, table="d")
    n0 = len(D._log)
    g = XtX.design_groups(D, "s")
    assert len(D._log) == n0
    assert isinstance(g, XtX.RemoteGroups) and g.design is D.__wrapped__ and g.key == "s"
    keep = df["x"].notna()
    L = design_matrix("y ~ f + x", df)
    lg = XtX.design_groups(L, df.loc[keep, "s"])
    # sorted by code point, as the local grouping (upper case first)
    assert g.levels["s"].tolist() == lg.levels["s"].tolist() == ["Bob", "Zed", "alpha", "beta"]
    assert g.G == 4 and g.n == D.n and g.shape == (D.n, 4) and len(g) == D.n
    assert g.counts.tolist() == np.bincount(lg.codes - 1).tolist()
    assert "RemoteGroups" in repr(g)
    assert len(D._log) == n0 + 1  # one GROUP BY on first use
    assert D.p == L.p  # resolve the separate design factor levels once
    # operations do not read the levels again: the same statements as the one-shot by=
    for _ in range(2):
        before = len(D._log)
        XtX.design_statistic(D, "sum", by="s", weights="w")
        one = D._log[before:]
        before = len(D._log)
        XtX.design_statistic(D, "sum", by=g, weights="w")
        assert D._log[before:] == one


@pytest.mark.parametrize("formula", ["y ~ f + x", "y ~ f * C(k)", "y ~ C(k) + f"])
def test_one_shot_and_local_agree(con, formula):
    d = _frame()
    d.loc[[3, 40, 41], "w"] = np.nan  # (C2: a missing weight makes its group missing)
    df = _load(con, d)
    D = design_matrix(formula, con, table="d")
    L = design_matrix(formula, df)
    keep = np.ones(len(df), dtype=bool) if "x" not in formula else df["x"].notna().to_numpy()
    for key in ("g", "s", "k"):
        g = XtX.design_groups(D, key)
        lg = XtX.design_groups(L, df.loc[keep, key])
        for stat in ("sum", "mean"):
            for w, wv in ((None, None), ("w", df.loc[keep, "w"].to_numpy())):
                for _ in range(2):  # repeated use
                    a = XtX.design_statistic(D, stat, by=g, weights=w)
                    b = XtX.design_statistic(D, stat, by=key, weights=w)
                    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
                    assert list(a.index) == list(b.index) and list(a.levels) == [key]
                    assert list(a.columns) == D.columns
                    e = XtX.design_statistic(L, stat, by=lg, weights=wv)
                    _same(a.to_numpy(), e.to_numpy())
                    assert list(a.index) == list(e.index)
        _same(g.T @ D, lg.T @ L)


def test_sums_of_columns_and_crosstab(con):
    d = _frame()
    d.loc[[5, 9], "y"] = np.nan
    df = _load(con, d)
    D = design_matrix("w ~ f + x", con, table="d")
    keep = df["x"].notna().to_numpy()
    L = design_matrix("w ~ f + x", df)
    g, h = XtX.design_groups(D, "g"), XtX.design_groups(D, "s")
    lg, lh = XtX.design_groups(L, df.loc[keep, "g"]), XtX.design_groups(L, df.loc[keep, "s"])
    sub = df.loc[keep]
    _same(g.T @ "w", lg.T @ sub["w"].to_numpy())
    _same(g.T @ "y", lg.T @ sub["y"].to_numpy())  # NaN in the groups of a missing y
    assert np.isnan(g.T @ "y").any()
    _same(g.T @ ["w", "2 * w"], lg.T @ np.column_stack([sub["w"], 2 * sub["w"]]))
    # a column of the design
    b = np.linspace(-1, 1, D.p)
    r = D.column("w") - D @ b
    _same(g.T @ r, lg.T @ (sub["w"].to_numpy() - L @ b), rtol=1e-10)
    np.testing.assert_array_equal((g.T @ h).toarray(), (lg.T @ lh).toarray())
    assert (g.T @ g).toarray().diagonal().tolist() == g.counts.tolist()


def test_errors(con):
    d = _frame()
    df = _load(con, d)
    D = design_matrix("y ~ f + x", con, table="d")
    E = design_matrix("y ~ f + x", con, table="d")  # the same data, another design
    g = XtX.design_groups(D, "g")
    with pytest.raises(ValueError, match="another remote design"):
        XtX.design_statistic(E, "sum", by=g)
    with pytest.raises(ValueError, match="different remote designs"):
        g.T @ XtX.design_groups(E, "s")
    with pytest.raises(ValueError, match="another remote design"):
        g.T @ E
    with pytest.raises(NotImplementedError, match="one key"):
        XtX.design_groups(D, ["g", "s"])
    with pytest.raises(ValueError, match="not a column"):
        XtX.design_groups(D, "g + 1")
    with pytest.raises(TypeError, match="name of a column"):
        XtX.design_groups(D, df["g"])
    with pytest.raises(NotImplementedError, match="levels="):
        XtX.design_groups(D, "g", levels=g.levels)
    with pytest.raises(ValueError, match="per group"):
        g @ np.ones(g.G + 1)
    # local and remote groupings do not mix
    L = design_matrix("y ~ f + x", df)
    lg = XtX.design_groups(L, df.loc[df["x"].notna(), "g"])
    with pytest.raises(TypeError):
        XtX.design_statistic(L, "sum", by=g)
    with pytest.raises(TypeError):
        XtX.design_statistic(D, "sum", by=lg)
    with pytest.raises(TypeError):
        lg.T @ D
    with pytest.raises(TypeError):
        g.T @ lg


def test_missing_keys(con):
    d = _frame()
    d["gf"] = d["g"].astype(float)
    d.loc[7, ["gf", "x"]] = [np.nan, 0.5]
    d["gs"] = d["s"].astype(object)
    d.loc[8, "gs"] = None
    d.loc[8, "x"] = np.nan  # a missing key on a row the design leaves out is not missing
    _load(con, d)
    con.execute("UPDATE d SET gf = 'NaN'::DOUBLE WHERE gf IS NULL")  # a NaN, not a NULL
    D = design_matrix("y ~ f + x", con, table="d")
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(D, "gf", lazy=False)
    g = XtX.design_groups(D, "gs")
    assert g.G == 4


def test_changed_table(con):
    d = _frame()
    _load(con, d)
    D = design_matrix("y ~ f + x", con, table="d")
    g = XtX.design_groups(D, "g", lazy=False)
    con.execute("UPDATE d SET g = 9 WHERE g = 0")  # a level disappears, an unseen one appears
    with pytest.raises(ValueError, match="not levels of the grouping"):
        XtX.design_statistic(D, "sum", by=g)
    con.execute("UPDATE d SET g = 1 WHERE g = 9")  # a level with no rows: sum 0, mean NaN
    s = XtX.design_statistic(D, "sum", by=g)
    m = XtX.design_statistic(D, "mean", by=g)
    at = list(s.index).index(0)
    assert (s.values[at] == 0).all() and np.isnan(m.values[at]).all()
    assert (g.T @ "y")[0] == 0


def test_grouping_with_scaled_or_filtered_design():
    # a scaled design has the groups of the design; a filtered design is another design
    import duckdb
    con = duckdb.connect()
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
    con.execute("CREATE TABLE d AS SELECT * FROM d")
    D = design_matrix("~x", con, table="d")
    g = XtX.design_groups(D, "g")
    _same(XtX.design_statistic(2 * D, "sum", by=g).values, [[4.0, 8.0], [4.0, 12.0]])
    with pytest.raises(ValueError, match="another remote design"):
        XtX.design_statistic(D.filter(D.column("x") > 1), "sum", by=g)
    con.close()


@pytest.mark.parametrize("ty", ["DECIMAL(20,0)", "HUGEINT", "UHUGEINT", "DECIMAL(38,3)", "BIGINT", "UBIGINT"])
def test_wide_integer_keys_stay_distinct(con, ty):
    # 2^53 and 2^53 + 1 are one float64: keys of types a frame holds as floats (or not at all) must not merge
    con.execute(f"""CREATE TABLE d AS SELECT y, w, f, CAST(k AS {ty}) AS k FROM (VALUES
        (1.0, 1.0, 'a', 9007199254740992), (2.0, 2.0, 'b', 9007199254740993), (4.0, 1.0, 'a', 9007199254740993),
        (8.0, 3.0, 'b', 3)) t(y, w, f, k)""")
    D = design_matrix("y ~ f", con, table="d")
    g = XtX.design_groups(D, "k")
    assert g.G == 3 and g.counts.tolist() == [1, 1, 2]
    assert [int(v) for v in g.levels["k"]] == [3, 2**53, 2**53 + 1]
    for w in (None, "w"):
        a = XtX.design_statistic(D, "mean", by=g, weights=w)
        b = XtX.design_statistic(D, "mean", by="k", weights=w)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
        assert list(a.index) == list(b.index) == list(g.levels["k"])
    _same(XtX.design_statistic(D, "sum", by="k", weights="w").to_numpy(), [[3.0, 3.0], [1.0, 0.0], [3.0, 2.0]])
    _same(g.T @ "y", [8.0, 1.0, 6.0])
    np.testing.assert_array_equal((g.T @ g).toarray(), np.diag([1.0, 1.0, 2.0]))


def test_narrow_decimal_keys_unchanged(con):
    con.execute("CREATE TABLE d AS SELECT y, CAST(k AS DECIMAL(10,2)) AS k FROM (VALUES (1.0, 1.5), (2.0, 2.25)) t(y, k)")
    D = design_matrix("y ~ 1", con, table="d")
    assert XtX.design_statistic(D, "sum", by="k").index.tolist() == [1.5, 2.25]
    assert XtX.design_groups(D, "k").levels["k"].tolist() == [1.5, 2.25]


def test_wide_integer_key_missing(con):
    con.execute("CREATE TABLE d AS SELECT y, CAST(k AS HUGEINT) AS k FROM (VALUES (1.0, 1), (2.0, NULL)) t(y, k)")
    D = design_matrix("y ~ 1", con, table="d")
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(D, "k", lazy=False)
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_statistic(D, "sum", by="k")


@pytest.mark.parametrize("key", ["s", "g", "w"])
def test_lazy_group_statistics(con, key):
    _load(con, _frame())
    D = design_matrix("y ~ f + x", con, table="d")
    g = XtX.design_groups(D, key, lazy=True)
    h = XtX.design_groups(D, key)
    y = D.column("y")
    Z = XtX.column_stack([D, y])
    for z in [y, Z, D]:
        expected = h.T @ z
        start = len(D._log)
        s = g.T @ z
        means = s / (g.counts if expected.ndim == 1 else g.counts[:, None])
        centered = z - g @ means
        assert len(D._log) == start
        _same(s.T @ s, expected.T @ expected)
        assert len(D._log) == start + 1
        got = centered.T @ centered
        assert len(D._log) == start + 2
        ref = z - h @ (expected / (h.counts if expected.ndim == 1 else h.counts[:, None]))
        np.testing.assert_allclose(got, ref.T @ ref, atol=1e-9)
        _same(s, expected)
        _same(s[0], expected[0])
    for weights in [None, "w"]:
        a = XtX.design_statistic(D, "mean", by=g, weights=weights)
        b = XtX.design_statistic(D, "mean", by=h, weights=weights)
        _same(a, b)
        _same(a.values.T @ a.values, b.values.T @ b.values)
        _same((g @ a).sum(axis=0), (h @ b).sum(axis=0))


def test_lazy_missing_values_and_second_sweep(con):
    d = _frame()
    d.loc[d["x"].notna().idxmax(), "y"] = np.nan
    _load(con, d)
    D = design_matrix("~ x", con, table="d")
    g = XtX.design_groups(D, "g", lazy=True)
    h = XtX.design_groups(D, "g")
    s, ref = g.T @ ["y", "x"], h.T @ ["y", "x"]
    _same(s.T @ s, ref.T @ ref)
    _same(s, ref)
    z = D.column("x")
    z = z - g @ ((g.T @ z) / g.counts)
    np.testing.assert_allclose(g.T @ z, np.zeros(g.G), atol=1e-10)
    start = len(D._log)
    t = g.T @ z
    np.testing.assert_allclose(t.T @ t, 0.0, atol=1e-16)
    assert len(D._log) == start + 1
    np.testing.assert_allclose((z - g @ (t / g.counts)).sum(), 0.0, atol=1e-10)


def test_automatic_groups_in_helper(con):
    _load(con, _frame())
    D = design_matrix("y ~ f + x", con, table="d")

    def centered(z):
        g = XtX.design_groups(z, "g")
        w = z - g @ ((g.T @ z) / g.counts[:, None])
        return w.T @ w

    expected = centered(D)
    start = len(D._log)
    with XtX.design_fuse() as out:
        out.output(gram=centered(D))
        assert len(D._log) == start
    assert len(D._log) == start + 1
    np.testing.assert_allclose(out["gram"], expected, atol=1e-9)
    g = XtX.design_groups(D, "g")
    with XtX.design_fuse() as out:
        means = XtX.design_statistic(D, "mean", by=g)
        w = D - g @ means
        out.output(gram=w.T @ w)
    assert len(D._log) == start + 2
    np.testing.assert_allclose(out["gram"], expected, atol=1e-9)
    with XtX.design_fuse() as out:
        out.output(counts=g.counts)
    assert isinstance(out["counts"], np.ndarray)
    np.testing.assert_array_equal(out["counts"], g.counts)
    assert len(D._log) == start + 3


def test_deferred_key_validation(con):
    d = _frame()
    d.loc[:, "bad"] = np.nan
    _load(con, d)
    D = design_matrix("y ~ f + x", con, table="d")
    g = XtX.design_groups(D, "bad")
    with pytest.raises(ValueError, match="missing values"):
        _ = g.levels
    with pytest.raises(Exception, match="missing values"):
        with XtX.design_fuse() as out:
            s = g.T @ D
            out.output(gram=s.T @ s)


@pytest.mark.parametrize("mode", ["scores", "gram", "within"])
def test_group_count_in_result(con, mode):
    _load(con, _frame())
    D = design_matrix("y ~ f + x", con, table="d")
    assert D.p == 4  # resolve design levels before measuring grouped products
    g = XtX.design_groups(D, "g")
    start = len(D._log)
    with XtX.design_fuse() as out:
        k = g.G
        s = g.T @ D
        if mode == "within":
            s = D - g @ (s / g.counts[:, None])
        out.output(k=k, a=s if mode == "scores" else s.T @ s)
    assert out["k"] == g.G == 5
    if mode == "scores":
        assert g.counts.sum() == D.n
        assert list(g.levels["g"]) == list(range(5))
    assert len(D._log) == start + 1
    if mode == "scores":
        _same(out["a"], g.T @ D)


def test_count_only(con):
    _load(con, _frame())
    D = design_matrix("y ~ f + x", con, table="d")
    start = len(D._log)
    with XtX.design_fuse() as out:
        out.output(k=XtX.design_groups(D, "g").G)
    assert out["k"] == 5
    assert len(D._log) == start + 1
    assert D._log[-1].startswith("SELECT COUNT(*) AS n ")


# The rows i, i + 3, i + 6, ... of the table have the same key: the labels of the groups with i = 0, 1 and 2, and their order.
# (An ENUM is a categorical: sorted as the labels of a statistic, and in the order of its type in a grouping, as in memory.)
KEYS = {
    "s": (["b", "A", "a"], [1, 2, 0]),
    "en": (["lo", "mid", "hi"], [2, 0, 1]),
    "big": ([2**53, 2**53 + 1, 2**53 + 2], [0, 1, 2]),
    "ub": ([2**64 - 616, 2**64 - 615, 2**64 - 614], [0, 1, 2]),
    "neg": ([-(10**30), -(10**30) - 1, -(10**30) - 2], [2, 1, 0]),
    "small": ([-1, 0, 1], [0, 1, 2]),
    "dec": ([-0.5, 0.0, 0.5], [0, 1, 2]),
    "dbl": ([0.0, 1 / 3, 2 / 3], [0, 1, 2]),
    "tm": (["10:00:00", "10:01:00", "10:02:00"], [0, 1, 2]),
}


@pytest.mark.parametrize("key", KEYS)
def test_every_statistic_has_the_same_groups(con, key):
    con.execute("CREATE TYPE mood AS ENUM ('lo', 'mid', 'hi')")
    con.execute(
        "CREATE TABLE d AS SELECT i AS id, (i % 7)::DOUBLE AS y, i::DOUBLE AS w, (['b', 'A', 'a'])[i % 3 + 1] AS s, "
        "(['lo', 'mid', 'hi'])[i % 3 + 1]::mood AS en, 9007199254740992 + i % 3 AS big, "
        "18446744073709551000 + (i % 3)::UBIGINT AS ub, -(1000000000000000000000000000000 + i % 3)::HUGEINT AS neg, "
        "(i % 3)::DECIMAL(38, 0) - 1 AS small, ((i % 3 - 1) / 2)::DECIMAL(20, 7) AS dec, (i % 3) / 3::DOUBLE AS dbl, "
        "TIME '10:00:00' + to_minutes(i % 3) AS tm, i % 5 AS g FROM range(60) AS t(i)")
    D = design_matrix("~ y", con, table="d")
    i = np.arange(60)
    X = np.column_stack([np.ones(60), i % 7])
    labels, order = KEYS[key]
    z = np.argsort(order)[i % 3]

    def same(index, order):
        index = [str(v) if isinstance(labels[0], str) else v for v in index]
        assert index == [labels[j] for j in order]

    for stat in ("sum", "mean", "min", "max", "var", "sd", "nobs"):
        r = XtX.design_statistic(D, stat, by=key)
        same(r.index, order)
        np.testing.assert_allclose(r.to_numpy(), XtX.design_statistic(X, stat, by=z).to_numpy(), err_msg=stat)
    np.testing.assert_allclose(XtX.design_statistic(D, "mean", by=key, weights="w").to_numpy(),
                               XtX.design_statistic(X, "mean", by=z, weights=i.astype(float)).to_numpy())
    # a grouping, whose keys are joined to the rows: one row for each
    if key == "en":
        order = [0, 1, 2]
        z = i % 3
    g, y = XtX.design_groups(D, key), D.column("y")
    same(g.levels[key], order)
    for stat in ("sum", "max"):
        same(XtX.design_statistic(D, stat, by=g).levels[key], order)
    assert list(g.counts) == [20, 20, 20]
    sums = np.bincount(z, X[:, 1])
    np.testing.assert_allclose(g.T @ y, sums)
    for means in (XtX.design_statistic(y, "mean", by=g), (sums / 20)[:, None]):
        e = (y - g @ means).to_frame(keep="id").sort_values("id")
        np.testing.assert_allclose(e.iloc[:, -1], X[:, 1] - (sums / 20)[z])
    # two groupings, also in products that stay in the database
    N = np.zeros((5, 3))
    np.add.at(N, (i % 5, z), 1)
    np.testing.assert_allclose((XtX.design_groups(D, "g").T @ g).toarray(), N)
    np.add.at(N := np.zeros((5, 3)), (i % 5, z), i)
    with XtX.design_fuse() as out:
        h, w = XtX.design_groups(D, "g"), D.column("w")
        C = h.T @ (w * XtX.design_groups(D, key))
        out.output(S=C.T @ (C / (h.T @ w)[:, None]))
    np.testing.assert_allclose(out["S"].toarray(), N.T @ (N / N.sum(axis=1, keepdims=True)))


def test_missing_key_has_one_message(con):
    con.execute("CREATE TABLE d AS SELECT * FROM (VALUES ('b', 1.0::DOUBLE, 1.0::DOUBLE), ('a', 2, 1), (NULL, 3, 1), "
                "('a', 7, 1)) AS t(k, x, w)")
    D = design_matrix("~ x", con, table="d")
    h = XtX.design_groups(D, "x")
    calls = [lambda s=s: XtX.design_statistic(D, s, by="k") for s in ("sum", "mean", "min", "max", "var", "sd", "nobs")]
    calls += [lambda s=s: XtX.design_statistic(XtX.design_groups(D, "k"), s, by=h) for s in ("nested", "components")]
    calls += [lambda: XtX.design_statistic(D, "mean", by="k", weights="w"), lambda: XtX.design_groups(D, "k").counts,
              lambda: XtX.design_groups(D, "k").T @ D.column("x")]
    for call in calls:
        with pytest.raises(ValueError, match="variable `k`.* has missing values"):
            call()


def test_labels_of_a_logical_key(con):
    con.execute("CREATE TABLE d AS SELECT i::DOUBLE AS x, i % 3 = 0 AS l FROM range(10) AS t(i)")
    d = con.execute("SELECT * FROM d").df()
    D, M = design_matrix("~ x", con, table="d"), design_matrix("~ x", d)
    for stat in ("sum", "mean", "min", "max", "var", "sd", "nobs"):
        a, b = XtX.design_statistic(D, stat, by="l"), XtX.design_statistic(M, stat, by=d["l"])
        assert a.index.dtype == b.index.dtype == bool and list(a.index) == list(b.index) == [False, True]
        _same(a, b)
        a, b = (XtX.design_statistic(x, stat, by=XtX.design_groups(x, k)) for x, k in ((D, "l"), (M, d["l"])))
        assert a.levels["l"].dtype == b.levels["l"].dtype == np.int32 and list(a.levels["l"]) == [0, 1]
        _same(a, b)
    g = XtX.design_groups(D, "l")
    np.testing.assert_array_equal((g @ np.array([5.0, 7.0])).to_frame().iloc[:, -1].sort_values(), [5] * 6 + [7] * 4)


@pytest.mark.parametrize("relation", [False, True])
def test_the_table_of_a_lookup_goes_once_nothing_refers_to_it(relation):
    """And not before: a filtered design and a grouped lookup still read it.  Only the tables of lookups are counted."""
    import gc

    x, g = np.array([1., 2., 4., 7., 9., 3.]), np.array([1, 1, 2, 2, 3, 3])
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(x DOUBLE, g INTEGER)")
        con.executemany("INSERT INTO d VALUES (?, ?)", list(zip(x.tolist(), g.tolist())))
        make = (lambda: design_matrix("~ x", con.table("d"))) if relation else (lambda: design_matrix("~ x", con, table="d"))

        def count():
            gc.collect()
            return con.execute("SELECT COUNT(*) FROM duckdb_tables() WHERE temporary AND table_name LIKE '\\_\\_xtx\\_lk%' "
                               "ESCAPE '\\'").fetchall()[0][0]

        D = make()
        G = XtX.design_groups(D, "g")
        kept = D.filter(G @ np.array([0., 5., 6.]) > 1)
        H = XtX.design_groups(D, "g", lazy=True)
        means = H @ XtX.design_statistic(D.column("x") * (G @ np.array([1., 2., 3.])), "mean", by=H)
        for i in range(30):
            np.asarray(G @ np.array([i, 2., 3.]))
        last = G @ np.array([1., 2., 3.])
        assert count() <= 3
        X = np.column_stack([np.ones(6), x])
        np.testing.assert_allclose(kept.crossprod(), X[g > 1].T @ X[g > 1])
        np.testing.assert_allclose(np.sort(np.asarray(last)), np.sort(g))
        np.testing.assert_allclose(np.asarray(means).sum(), (x * g).sum())
        # those of a design that is gone go with the next statement of another on the connection
        del D, G, H, kept, means, last
        gc.collect()
        assert make().n == 6
        assert count() == 0


@pytest.mark.parametrize("key", ["g", "s"])
def test_one_statement_for_a_new_grouping(con, key):
    d = _load(con, _frame())
    D = design_matrix("y ~ x + f", con, table="d")
    D.p  # (reads the levels of f)
    kept = d[d["x"].notna()]
    rows, crosstab = kept.groupby(key).size(), pd.crosstab(kept[key], kept["k"])
    for product, expected in [
        (lambda g: (g.T @ D)[:, 0], rows),
        (lambda g: g.T @ "y", kept.groupby(key)["y"].sum()),
        (lambda g: (g.T @ XtX.design_groups(D, "k")).toarray(), crosstab),
        (lambda g: (XtX.design_groups(D, "k").T @ g).toarray().T, crosstab),
    ]:
        g = XtX.design_groups(D, key)
        before = len(D._log)
        out = product(g)
        assert g.levels[key].tolist() == rows.index.tolist() and np.array_equal(g.counts, rows)
        assert len(D._log) - before == 1
        np.testing.assert_allclose(out, expected)


def test_the_advice_of_the_error_of_a_gram_by_group_works(con):
    d = _load(con, _frame())
    D = design_matrix("~ x", con, table="d")
    with pytest.raises(NotImplementedError, match="design in memory") as e:
        D.crossprod(by="g")
    advice = re.search("`(D.filter.*)`", str(e.value))[1]
    rows = design_matrix("~ x", d[(d["g"] == 1) & d["x"].notna()])
    np.testing.assert_allclose(eval(advice, {"D": D}), rows.crossprod(), rtol=1e-12)


@pytest.mark.parametrize("key", ["[g]", "{'a': g}", "MAP {'a': g}", "CAST(CAST(g AS VARCHAR) AS BLOB)"])
def test_a_key_whose_values_cannot_be_labels(con, key):
    _load(con, _frame())
    con.execute(f"CREATE TABLE e AS SELECT *, {key} AS k2 FROM d")
    D = design_matrix("~ x", con, table="e")
    g = XtX.design_groups(D, "k2")
    for f in (lambda: g.T @ D, lambda: XtX.design_groups(D, "k2").G, lambda: XtX.design_statistic(D, "sd", by="k2")):
        with pytest.raises(ValueError, match="grouping variable `k2` cannot be the labels"):
            f()
    # (a product that does not bring the keys to Python works)
    y = D.column("y")
    want = XtX.design_groups(D, "g", lazy=True)
    g = XtX.design_groups(D, "k2", lazy=True)
    np.testing.assert_allclose((y - g @ (g.T @ y)).sum(), (y - want @ (want.T @ y)).sum(), rtol=1e-12)


def test_a_key_of_numbers_and_text_on_sqlite():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE d (x REAL, g INTEGER)")
    con.executemany("INSERT INTO d VALUES (?, ?)", [(1, 1), (2, 2), (3, "NA"), (4, 1)])
    D = design_matrix("~ x", con, table="d")
    for f in (lambda: XtX.design_groups(D, "g").T @ D, lambda: XtX.design_groups(D, "g").levels,
              lambda: XtX.design_statistic(D, "sum", by="g"), lambda: XtX.design_statistic(D, "sd", by="g")):
        with pytest.raises(ValueError, match="grouping variable `g` cannot be the labels of groups: .* numbers and text"):
            f()
