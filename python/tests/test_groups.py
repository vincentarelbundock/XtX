"""design_groups(): codes, levels, operators and design_statistic(by=Groups)
against pandas and numpy on the dense matrix."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
import scipy.sparse

import XtX


def _data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.normal(size=n),
        "f": rng.choice(["a", "b", "c"], n),
        "firm": rng.choice(["b", "B", "a", "Z", "_x"], n),
        "i": rng.integers(-3, 4, n),
        "r": rng.choice([-1.5, 0.0, 2.25, 1e6], n),
        "b": rng.random(n) < 0.4,
        "big": rng.choice([10**12, -10**12, 5], n),
    })


@pytest.fixture(scope="module")
def d():
    return _data()


@pytest.fixture(scope="module")
def D(d):
    return design_matrix("y ~ x + f", d)


def _only(g):
    """The levels of a grouping by one variable."""
    (levels,) = g.levels.values()
    return levels


def _ref_levels(frame):
    """Sorted distinct rows and the codes of the rows, by pandas."""
    u = frame.drop_duplicates().sort_values(list(frame.columns)).reset_index(drop=True)
    m = frame.merge(u.reset_index().rename(columns={"index": "__c"}), on=list(frame.columns), how="left")
    return u, m["__c"].to_numpy() + 1


@pytest.mark.parametrize("cols", [["i"], ["r"], ["b"], ["big"], ["f"], ["firm"], ["i", "f"], ["firm", "b", "r"],
                                  ["f", "i", "firm"]])
def test_codes_and_levels(d, D, cols):
    g = XtX.design_groups(D, d[cols])
    u, codes = _ref_levels(d[cols].assign(**{c: d[c].astype(int) for c in cols if d[c].dtype == bool}))
    assert g.codes.dtype == np.int32 and g.n == len(d) and g.design is D.__wrapped__
    assert np.array_equal(g.codes, codes)
    assert g.G == len(u)
    assert list(g.levels) == cols
    for c in cols:
        assert np.array_equal(g.levels[c], u[c].to_numpy())


def test_level_order_cases():
    d = pd.DataFrame({"y": np.arange(8.0)})
    D = design_matrix("y ~ 1", d)
    s = pd.Series(["b", "B", "a", "A", "_", "b", "é", "Z"])
    assert _only(XtX.design_groups(D, s)).tolist() == ["A", "B", "Z", "_", "a", "b", "é"]
    neg = np.array([3, -1, -10, 0, 3, -1, 7, -10])
    assert _only(XtX.design_groups(D, neg)).tolist() == [-10, -1, 0, 3, 7]
    fl = np.array([0.5, -2.5, 0.0, -0.0, 1e10, -1e10, 0.5, 2.0])
    assert _only(XtX.design_groups(D, fl)).tolist() == [-1e10, -2.5, 0.0, 0.5, 2.0, 1e10]
    wide = np.array([5, -(2**30), 2**30, 5, 7, 7, 3, 3])  # hashed, not direct
    g = XtX.design_groups(D, wide)
    assert _only(g).tolist() == sorted(set(wide.tolist()))
    assert np.array_equal(_only(g)[g.codes - 1], wide)
    b = np.array([True, False, True, True, False, True, True, False])
    g = XtX.design_groups(D, b)
    assert _only(g).tolist() == [0, 1] and _only(g).dtype.kind == "i"
    assert np.array_equal(g.codes, b.astype(int) + 1)
    # only True: one level
    assert XtX.design_groups(D, np.ones(8, dtype=bool)).G == 1
    # a categorical sorts in the order of its categories, and drops unused ones
    cat = pd.Categorical(["m", "z", "a", "m", "z", "z", "m", "m"], categories=["z", "q", "m", "a"])
    g = XtX.design_groups(D, pd.Series(cat, name="k"))
    assert list(g.levels) == ["k"]
    assert g.levels["k"].tolist() == ["z", "m", "a"]
    assert isinstance(g.levels["k"], np.ndarray)
    assert np.array_equal(g.codes, [2, 1, 3, 2, 1, 1, 2, 2])
    # several keys: first key slowest
    k1 = np.array([2, 1, 2, 1, 2, 1, 2, 1])
    k2 = pd.Categorical(list("yyxxyyxx"), categories=["y", "x"])
    g = XtX.design_groups(D, {"a": k1, "b": k2})
    assert g.levels["a"].tolist() == [1, 1, 2, 2] and g.levels["b"].tolist() == ["y", "x", "y", "x"]


def test_key_forms(d, D):
    g1 = XtX.design_groups(D, d["firm"])
    assert list(g1.levels) == ["firm"]
    g2 = XtX.design_groups(D, d["firm"].to_numpy())
    assert list(g2.levels) == ["key"] and np.array_equal(g1.codes, g2.codes)
    g3 = XtX.design_groups(D, [d["firm"], d["i"]])
    g4 = XtX.design_groups(D, d[["firm", "i"]])
    assert np.array_equal(g3.codes, g4.codes) and list(g3.levels) == ["firm", "i"]
    g5 = XtX.design_groups(D, {"u": d["i"], "v": d["b"]})
    assert list(g5.levels) == ["u", "v"]
    try:
        import polars as pl
    except ImportError:
        pl = None
    if pl is not None:
        gp = XtX.design_groups(D, pl.Series("firm", d["firm"].tolist()))
        assert np.array_equal(gp.codes, g1.codes) and list(gp.levels) == ["firm"]
        # an unnamed polars Series (name ""), and polars Series in a list
        assert list(XtX.design_groups(D, pl.Series(d["firm"].tolist())).levels) == ["key"]
        gl = XtX.design_groups(D, [pl.Series("firm", d["firm"].tolist()), pl.Series(d["i"].tolist())])
        assert list(gl.levels) == ["firm", "key2"] and np.array_equal(gl.codes, g3.codes)


def test_group_ops_against_dense(d, D):
    X = np.asarray(D)
    g = XtX.design_groups(D, d[["f", "i"]])
    # the indicator matrix, dense
    I = np.zeros((g.n, g.G))
    I[np.arange(g.n), g.codes - 1] = 1
    # g.T @ D, g.T @ Y
    assert np.allclose(g.T @ D, I.T @ X)
    Y = np.random.default_rng(5).normal(size=(g.n, 3))
    assert np.allclose(g.T @ Y, I.T @ Y)
    assert np.allclose(g.T @ Y[:, 0], I.T @ Y[:, 0])
    assert (g.T @ Y[:, 0]).shape == (g.G,)
    assert np.allclose(g.T @ pd.DataFrame(Y), I.T @ Y)
    # g @ values
    V = np.random.default_rng(6).normal(size=(g.G, 2))
    assert np.allclose(g @ V, I @ V)
    assert np.allclose(g @ V[:, 0], I @ V[:, 0])
    assert (g @ V[:, 0]).shape == (g.n,)
    # the within transformation
    m = (g.T @ Y) / (g.T @ np.ones(g.n))[:, None]
    assert np.allclose(Y - g @ m, Y - pd.DataFrame(Y).groupby(g.codes).transform("mean").to_numpy())
    # a scaled design
    s = np.random.default_rng(7).uniform(1, 2, g.n)
    assert np.allclose(g.T @ (s * D), I.T @ (s[:, None] * X))
    # non-finite columns are kept as NaN in their group
    Z = Y.copy()
    Z[3, 1] = np.nan
    S = g.T @ Z
    assert np.isnan(S[g.codes[3] - 1, 1]) and np.isfinite(np.delete(S[:, 1], g.codes[3] - 1)).all()
    assert D.n == g.n


def test_crosstab(d, D):
    g1 = XtX.design_groups(D, d["firm"])
    g2 = XtX.design_groups(D, d[["f", "b"]])
    ct = g1.T @ g2
    assert scipy.sparse.issparse(ct) and ct.format == "csr" and ct.shape == (g1.G, g2.G)
    ref = pd.crosstab(g1.codes, g2.codes).reindex(index=range(1, g1.G + 1), columns=range(1, g2.G + 1), fill_value=0)
    assert np.array_equal(ct.toarray(), ref.to_numpy())
    assert ct.sum() == g1.n
    # against the levels, by value
    lv1 = g1.levels["firm"]
    ref2 = pd.crosstab(d["firm"], [d["f"], d["b"]])
    assert np.array_equal(ct.toarray(), ref2.reindex(index=lv1).to_numpy())
    assert np.array_equal((g1.T @ g1).toarray(), np.diag(np.bincount(g1.codes - 1)))


def test_design_statistic_by_groups(d, D):
    X = np.asarray(D)
    w = np.random.default_rng(8).uniform(0.5, 2, len(d))
    for cols in (["firm"], ["f", "i"]):
        g = XtX.design_groups(D, d[cols])
        for stat in ("sum", "mean"):
            for ww in (None, w):
                got = XtX.design_statistic(D, stat, by=g, weights=ww)
                ww_ = np.ones(len(d)) if ww is None else ww
                num = pd.DataFrame(X * ww_[:, None]).groupby(g.codes).sum()
                if stat == "mean":
                    num = num.div(pd.Series(ww_).groupby(g.codes).sum(), axis=0)
                assert list(got.columns) == D.columns
                assert np.allclose(got.to_numpy(), num.to_numpy())
                assert got.levels is not g.levels and list(got.levels) == cols
                for name, values in g.levels.items():
                    assert got.levels[name].dtype == values.dtype
                    np.testing.assert_array_equal(got.levels[name], values)
                assert np.array_equal(got["x"], got.values[:, D.columns.index("x")])
        rows = list(zip(*(g.levels[c].tolist() for c in cols)))
        assert list(got.index) == (rows if len(cols) > 1 else [r[0] for r in rows])
        first = cols[0]
        original = g.levels[first].copy()
        if got.levels[first].flags.writeable:
            got.levels[first][0] = "changed"
        got.levels[first] = np.full(g.G, "changed")
        np.testing.assert_array_equal(g.levels[first], original)
        again = XtX.design_statistic(D, "sum", by=g)
        np.testing.assert_array_equal(again.levels[first], original)
    # the by= array behaviour is unchanged
    a = XtX.design_statistic(D, "sum", by=d["firm"])
    b = XtX.design_statistic(D, "sum", by=XtX.design_groups(D, d["firm"]))
    assert np.allclose(a.to_numpy(), b.to_numpy()) and list(a.index) == list(b.index)
    assert list(a.levels) == ["by"] and list(b.levels) == ["firm"]
    # a scaled design and weights
    s = np.random.default_rng(9).uniform(1, 2, len(d))
    g = XtX.design_groups(s * D, d["f"])
    got = XtX.design_statistic(s * D, "mean", by=g, weights=w)
    ref = pd.DataFrame(X * (s * w)[:, None]).groupby(g.codes).sum().div(pd.Series(w).groupby(g.codes).sum(), axis=0)
    assert np.allclose(got.to_numpy(), ref.to_numpy())


def test_row_selection_makes_a_new_design(d, D):
    sel = np.flatnonzero(d["f"] != "c")
    g = XtX.design_groups(D[sel], d["f"].to_numpy()[sel])
    assert g.n == len(sel) and _only(g).tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="rows"):
        XtX.design_statistic(D, "sum", by=g)
    with pytest.raises(ValueError, match="one value per row"):
        XtX.design_groups(D, d["f"].to_numpy()[sel])


def test_levels_argument(d, D):
    g = XtX.design_groups(D, d[["f", "i"]])
    new = d.iloc[:60].copy()
    D2 = design_matrix("y ~ x", new)
    sub = pd.DataFrame(g.levels).iloc[::2].reset_index(drop=True)
    g2 = XtX.design_groups(D2, new[["f", "i"]], levels=sub)
    assert g2.G == len(sub) and g2.n == 60
    key = new[["f", "i"]].reset_index(drop=True).merge(sub.reset_index(), how="left", on=["f", "i"])["index"]
    assert np.array_equal(g2.codes, key.fillna(-1).to_numpy().astype(int) + 1)
    assert (g2.codes == 0).any()
    v = np.arange(1.0, len(sub) + 1)
    out = g2 @ v
    assert np.array_equal(np.isnan(out), g2.codes == 0)
    assert np.array_equal(out[g2.codes > 0], v[g2.codes[g2.codes > 0] - 1])
    with pytest.raises(ValueError, match="without a group"):
        g2.T @ np.ones(60)
    with pytest.raises(ValueError, match="without a group"):
        XtX.design_statistic(D2, "sum", by=g2)
    # a missing key is not an error with levels=: code 0
    k = pd.Series(["a", None, "b"] * 20)
    gl = XtX.design_groups(D2, k, levels=pd.DataFrame({"key": ["a", "b"]}))
    assert np.array_equal(gl.codes[:3], [1, 0, 2])
    # the same levels reproduce the grouping
    g3 = XtX.design_groups(D, d[["f", "i"]], levels=g.levels)
    assert np.array_equal(g3.codes, g.codes)
    # booleans against integer levels
    gb = XtX.design_groups(D, d["b"])
    assert np.array_equal(XtX.design_groups(D, d["b"], levels=gb.levels).codes, gb.codes)


def test_errors(d, D):
    n = len(d)
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(D, np.where(np.arange(n) == 3, np.nan, 1.0))
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(D, pd.Series(np.where(np.arange(n) == 3, None, "a")))
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(D, pd.Categorical(np.where(np.arange(n) == 3, None, "a")))
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(D, {"a": d["i"], "b": np.where(np.arange(n) == 0, np.nan, 1.0)})
    with pytest.raises(ValueError, match="one value per row"):
        XtX.design_groups(D, np.arange(n - 1))
    with pytest.raises(ValueError, match="`nope` is not a variable of the data"):
        XtX.design_groups(D, "nope")
    np.testing.assert_array_equal(XtX.design_groups(np.zeros((n, 2)), d["f"]).codes,
                                  XtX.design_groups(D, d["f"]).codes)
    # (the design is `x`, as in the other functions and in R: `D` is no argument)
    with pytest.raises(TypeError):
        XtX.design_groups(D=D, key=d["f"])
    np.testing.assert_array_equal(XtX.design_groups(x=D, key=d["f"]).codes, XtX.design_groups(D, d["f"]).codes)
    with pytest.raises(ValueError):
        XtX.design_groups(D, [])
    g = XtX.design_groups(D, d["f"])
    with pytest.raises(ValueError, match="one value"):
        g @ np.ones(g.G + 1)
    with pytest.raises(ValueError, match="one row per row"):
        g.T @ np.ones(n - 1)
    with pytest.raises(ValueError, match="different numbers of rows"):
        g.T @ XtX.design_groups(D[:10], d["f"].to_numpy()[:10])
    with pytest.raises(ValueError, match="levels"):
        XtX.design_groups(D, d["f"], levels=pd.DataFrame({"a": ["a"], "b": ["b"]}))


def test_repr_and_shape(d, D):
    g = XtX.design_groups(D, d["firm"])
    assert g.shape == (len(d), g.G) and g.T.shape == (g.G, len(d)) and g.T.T is g
    assert "5 groups" in repr(g) and "firm" in repr(g)


def test_int32_min_is_a_value_not_missing():
    # INT_MIN is the core's missing integer, but a valid int32 key (xtx#e2yy)
    lo = np.iinfo(np.int32).min
    k32 = np.array([1, lo, 7, lo, 1, 2**31 - 1], dtype=np.int32)
    D = XtX.from_array(np.ones((6, 1)))
    g32, g64 = XtX.design_groups(D, k32), XtX.design_groups(D, k32.astype(np.int64))
    np.testing.assert_array_equal(g32.codes, g64.codes)
    np.testing.assert_array_equal(g32.codes, [2, 1, 3, 1, 2, 4])
    np.testing.assert_array_equal(g32.levels["key"], g64.levels["key"])
    y = np.arange(6.0)
    np.testing.assert_array_equal(g32.T @ y, g64.T @ y)
    m32 = XtX.design_groups(D, k32[::-1].copy(), levels=g32.levels)
    m64 = XtX.design_groups(D, k32[::-1].astype(np.int64), levels=g64.levels)
    np.testing.assert_array_equal(m32.codes, m64.codes)
    np.testing.assert_array_equal(m32.codes, g32.codes[::-1])
    # composite keys too
    gc = XtX.design_groups(D, [k32, np.array([0, 0, 0, 1, 0, 0])])
    np.testing.assert_array_equal(gc.codes, [3, 1, 4, 2, 3, 5])
    # nullable missing values are still missing
    with pytest.raises(ValueError, match="missing"):
        XtX.design_groups(D, pd.Series([1, None, 3, 4, 5, 6], dtype="Int32"))
    with pytest.raises(ValueError, match="missing"):
        XtX.design_groups(D, pd.Series([lo, None, 3, 4, 5, 6], dtype="Int64"))


def test_composite_key_names_do_not_collide():
    # generated names avoid every given name; one levels column per input (xtx#e2yy)
    D = XtX.from_array(np.ones((3, 1)))
    keys = [pd.Series([1, 1, 1], name="a"), pd.Series([2, 3, 2], name="a"),
            pd.Series([4, 4, 5], name="a1"), pd.Series([6, 6, 6], name="a"),
            pd.Series([7, 7, 7], name="a2"), pd.Series([8, 9, 9], name="a1"),
            np.array([0, 1, 1]), pd.Series([1, 1, 1], name="key7")]
    g = XtX.design_groups(D, keys)
    assert list(g.levels) == ["a", "a3", "a1", "a4", "a2", "a11", "key7", "key71"]
    np.testing.assert_array_equal(g.codes, [1, 3, 2])
    for j, k in enumerate(keys):  # each level row holds the values of its group
        np.testing.assert_array_equal(list(g.levels.values())[j][g.codes - 1], np.asarray(k))
    assert len(pd.DataFrame(g.levels).drop_duplicates()) == g.G
    m = XtX.design_groups(D, keys, levels=g.levels)
    np.testing.assert_array_equal(m.codes, g.codes)


def test_dataframe_key_with_repeated_labels():
    # columns read by position: a repeated label is one variable each (Roborev 1315)
    D = XtX.from_array(np.ones((4, 1)))
    k = pd.DataFrame([[1, 2], [1, 3], [2, 2], [1, 2]], columns=["a", "a"])
    g = XtX.design_groups(D, k)
    ref = XtX.design_groups(D, pd.DataFrame({"a": k.iloc[:, 0], "b": k.iloc[:, 1]}))
    assert np.array_equal(g.codes, ref.codes)
    assert list(g.levels) == ["a", "a1"]
    assert np.array_equal(list(g.levels.values()), list(ref.levels.values()))


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_group_batch_narrow_indices(dtype):
    x = np.arange(1., 301)
    D = XtX.from_array(x[:, None])
    sel = np.array([np.iinfo(dtype).max, 0], dtype=dtype)
    np.testing.assert_array_equal(D.crossprod(by=x, groups=sel)[:, 0, 0], x[sel] ** 2)


@pytest.mark.parametrize("sequence", [list, tuple])
def test_mixed_group_labels(sequence):
    D = XtX.from_array([[1.], [2.], [3.]])
    by = sequence([1, "1", 1])
    g = XtX.design_groups(D, by)
    assert _only(g).tolist() == [1, "1"]
    np.testing.assert_array_equal(g.codes, [1, 2, 1])
    np.testing.assert_array_equal(D.crossprod(by=by)[:, 0, 0], [10., 4.])
    sums = XtX.design_statistic(D, by=by)
    assert sums.index.tolist() == [1, "1"]
    np.testing.assert_array_equal(sums.values[:, 0], [4., 2.])
    missing = sequence([1, np.nan, "a"])
    with pytest.raises(ValueError, match="missing"):
        D.crossprod(by=missing)
    with pytest.raises(ValueError, match="missing"):
        XtX.design_statistic(D, by=missing)
    with pytest.raises(ValueError, match="missing"):
        XtX.design_groups(D, missing)


def test_codes_are_read_only():
    """The core checks the codes, then indexes by them without the GIL."""
    D = design_matrix("~ x", pd.DataFrame({"x": [1.0, 2.0, 3.0], "g": ["a", "b", "a"]}))
    g = XtX.design_groups(D, "g")
    with pytest.raises(ValueError, match="read-only"):
        g.codes[0] = 99
    np.testing.assert_array_equal(g.codes, [1, 2, 1])
    np.testing.assert_array_equal(g.T @ np.ones(3), [2, 1])


def test_terms_without_a_level_or_a_column_are_refused():
    from XtX import _core

    x, code = np.asfortranarray(np.ones((3, 1))), np.ones(3, dtype=np.int32)
    ok = lambda terms, p: _core.struct_ok(_core.Design(3, p, terms), 1e6)  # noqa: E731
    assert ok([(0, 1, [("n", 0, x)])], 1) == 1
    empty = [(0, 1, [("n", 0, x)]), (1, 0, [("f", 1, code, np.zeros((1, 0), order="F"))])]
    assert ok(empty, 1) == 0


@pytest.mark.parametrize("p", [1, 7])
def test_dense_group_order_at_partial_boundaries(p):
    n = 65539
    x = np.zeros((n, p), order="F")
    x[[0, 2048, 2049]] = np.array([1e16, -1e16, 1.0])[:, None]
    x[3::4, -1] = np.nan
    design = XtX.from_array(x)
    codes = np.zeros(n, dtype=np.int32)
    codes[3::4] = 1
    groups = XtX.design_groups(design, codes)
    expected = np.zeros((2, p))
    np.add.at(expected, codes, x)
    assert expected[0, 0] == 1
    old = XtX.options(threads=1)
    try:
        for t in (1, 4):
            XtX.options(threads=t)
            np.testing.assert_array_equal(groups.T @ design, expected)
            means = XtX.design_statistic(design, "mean", by=groups).values
            np.testing.assert_array_equal(means, expected / np.bincount(codes)[:, None])
    finally:
        XtX.options(**old)
