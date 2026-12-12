"""Remote designs on Parquet files, and design_moments() of a remote design (XtX._remote_source)."""

import numpy as np
import pandas as pd
import pytest

import XtX

duckdb = pytest.importorskip("duckdb")

RTOL = 1e-12


def _frame(n=300, seed=3, na=False):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.normal(size=n),
        "z": rng.uniform(0.5, 2.0, size=n),
        "f": rng.choice(["a", "b", "c"], size=n),
        "w": rng.uniform(0.5, 2.0, size=n),
    })
    if na:
        d.loc[rng.choice(n, 15, replace=False), "x"] = np.nan
        d.loc[rng.choice(n, 10, replace=False), "f"] = None
    return d


def _write(d, path):
    c = duckdb.connect()
    c.register("d", d)
    c.execute(f"COPY d TO '{path}' (FORMAT PARQUET)")
    c.close()
    # what the in-memory design sees: the file as DuckDB reads it
    c = duckdb.connect()
    out = c.execute(f"SELECT * FROM read_parquet('{path}')").df()
    c.close()
    return out


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) <= rtol * max(np.nanmax(np.abs(b)), 1e-300)


@pytest.fixture
def files(tmp_path):
    d = _frame()
    a, b = d.iloc[:120], d.iloc[120:]
    ma = _write(a, tmp_path / "part1.parquet")
    mb = _write(b, tmp_path / "part2.parquet")
    return tmp_path, pd.concat([ma, mb], ignore_index=True)


@pytest.mark.parametrize("formula", ["y ~ x + z", "y ~ f * x", "y ~ 0 + f + np.log(z)"])
def test_parquet_forms_equal_memory(files, formula):
    path, mem = files
    M = XtX.design_matrix(formula, mem)
    for src in (str(path / "*.parquet"), [str(path / "part1.parquet"), str(path / "part2.parquet")],
                path / "part1.parquet" if False else str(path / "part*.parquet")):
        R = XtX.design_matrix(formula, src)
        assert isinstance(R, XtX._remote.RemoteDesign)
        assert R.columns == M.columns and R.n == M.n
        _close(R.crossprod(), M.crossprod())
        _close(R.T @ "y", M.T @ mem["y"].to_numpy())
        _close(R.crossprod(weights="w"), M.crossprod(weights=mem["w"].to_numpy()))


def test_single_path_and_pathlike(files):
    path, _ = files
    one = XtX.design_matrix("y ~ x", str(path / "part1.parquet"))
    assert one.n == 120
    assert XtX.design_matrix("y ~ x", path / "part1.parquet").n == 120


def test_missing_values_in_files(tmp_path):
    mem = _write(_frame(na=True), tmp_path / "a.parquet")
    R = XtX.design_matrix("y ~ f + x", str(tmp_path / "a.parquet"))
    M = XtX.design_matrix("y ~ f + x", mem)
    assert R.n == M.n
    _close(R.crossprod(), M.crossprod())


def test_statement_is_rs(files):
    path, _ = files
    p = str(path / "part1.parquet")
    R = XtX.design_matrix("y ~ x", p)
    assert R._source == "SELECT * FROM read_parquet(['%s'])" % p
    R = XtX.design_matrix("y ~ x", ["it's.parquet", "b.parquet"][:0] or [p, p])
    assert R._source == "SELECT * FROM read_parquet(['%s', '%s'])" % (p, p)


def test_parquet_errors(files, tmp_path):
    path, _ = files
    with pytest.raises(ValueError, match="only with a connection"):
        XtX.design_matrix("y ~ x", str(path / "*.parquet"), table="d")
    with pytest.raises(ValueError, match="only with a connection"):
        XtX.design_matrix("y ~ x", str(path / "*.parquet"), sql="SELECT 1")
    with pytest.raises(Exception):  # no such file
        XtX.design_matrix("y ~ x", str(tmp_path / "nothing*.parquet"))


def test_private_connection_belongs_to_the_design(files):
    import gc
    import weakref

    path, _ = files
    R = XtX.design_matrix("y ~ x", str(path / "*.parquet"))
    ref = weakref.ref(R._con)
    R.crossprod()
    del R
    gc.collect()
    assert ref() is None


# -- design_moments ------------------------------------------------------------


@pytest.fixture
def table():
    c = duckdb.connect()
    d = _frame(na=True)
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    yield c, c.execute("SELECT * FROM d").df()
    c.close()


@pytest.mark.parametrize("formula", ["y ~ x + z", "y ~ f * x", "y ~ 0 + f + x"])
@pytest.mark.parametrize("weighted", [False, True])
def test_design_moments_equal_memory(table, formula, weighted):
    con, mem = table
    R = XtX.design_matrix(formula, con, table="d")
    # the rows the design uses
    keep = mem[["x", "f"]].notna().all(axis=1) if "f" in formula else mem["x"].notna()
    if "x" not in formula:
        keep = mem["f"].notna()
    use = mem[keep].reset_index(drop=True)
    M = XtX.design_matrix(formula, use)
    z, w = use["y"].to_numpy(), (use["w"].to_numpy() if weighted else None)
    want = XtX.design_moments(M, z, weights=w)
    got = XtX.design_moments(R, "y", weights="w" if weighted else None)
    for k in ("xtx", "xty", "yty", "tss"):
        _close(got[k], want[k])
    assert got["n"] == len(use)
    _close(got["sumw"], w.sum() if weighted else len(use))
    _close(got["sumy"], (z * (1 if w is None else w)).sum())
    assert got["xty"].shape == want["xty"].shape


def test_design_moments_sql_expression_and_uncentered(table):
    con, mem = table
    R = XtX.design_matrix("y ~ f + z", con, table="d")
    use = mem[mem["f"].notna()].reset_index(drop=True)
    M = XtX.design_matrix("y ~ f + z", use)
    z = (np.exp(use["y"]) + use["z"]).to_numpy()
    want = XtX.design_moments(M, z, weights=use["w"].to_numpy())
    got = XtX.design_moments(R, "exp(s.y) + s.z", weights="w * 1")
    for k in ("xtx", "xty", "yty", "tss"):
        _close(got[k], want[k])
    nc = XtX.design_moments(R, "y", centered=False)
    assert "tss" not in nc and "sumy" not in nc
    _close(nc["xtx"], XtX.design_moments(M, use["y"].to_numpy(), centered=False)["xtx"])


def test_design_moments_missing_response(table):
    con, _ = table
    con.execute("UPDATE d SET y = NULL WHERE f IS NOT NULL AND rowid = (SELECT MIN(rowid) FROM d WHERE f IS NOT NULL)")
    R = XtX.design_matrix("y ~ f + z", con, table="d")
    got = XtX.design_moments(R, "y")
    assert np.isnan(got["yty"]) and np.isnan(got["tss"]) and np.isnan(got["xty"]).all()
    assert not np.isnan(got["xtx"]).any()


def test_design_moments_on_parquet(files):
    path, mem = files
    R = XtX.design_matrix("y ~ f + x", str(path / "*.parquet"))
    M = XtX.design_matrix("y ~ f + x", mem)
    want = XtX.design_moments(M, mem["y"].to_numpy(), weights=mem["w"].to_numpy())
    got = XtX.design_moments(R, "y", weights="w")
    for k in ("xtx", "xty", "yty", "tss"):
        _close(got[k], want[k])


def test_design_moments_errors(table):
    con, mem = table
    R = XtX.design_matrix("y ~ x", con, table="d")
    with pytest.raises(TypeError):
        XtX.design_moments(R, mem["y"].to_numpy())


def test_design_moments_zero_and_tiny_weights():
    # the second scan, as in memory: a finite response of zero weight adds nothing, a tiny weight on a large
    # deviation its representable weighted square, and a zero total weight stays NaN
    c = duckdb.connect()
    d = pd.DataFrame({"y": [1., 3., 1e200, 5.], "w": [1., 1., 0., 0.], "t": [1., 1., 1e-300, 0.]})
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    R = XtX.design_matrix("y ~ 1", c, table="d")
    assert XtX.design_moments(R, "y", weights="w")["tss"] == 2.0
    assert np.isclose(XtX.design_moments(R, "y", weights="t")["tss"], 1e100, rtol=1e-14, atol=0)
    assert np.isnan(XtX.design_moments(R, "y", weights="0 * w")["tss"])
    # a deviation z - zbar that overflows
    t = 2.0**-1070
    c.register("df2", pd.DataFrame({"y": [1e308, -1e308], "w": [1., 0.], "t": [1., t]}))
    c.execute("CREATE TABLE d2 AS SELECT * FROM df2")
    R2 = XtX.design_matrix("y ~ 1", c, table="d2")
    assert XtX.design_moments(R2, "y", weights="w")["tss"] == 0.0
    assert np.isclose(XtX.design_moments(R2, "y", weights="t")["tss"], 4 * ((t * 1e308) * 1e308), rtol=1e-14, atol=0)
    c.close()


def test_design_moments_weighted_products_extremes():
    # the products of the scan, as in memory: a zero weight on a huge response or column adds nothing (0 * Inf is
    # NaN), a tiny weight its representable product; a missing weight (NULL or NaN) makes the sums missing, and a NaN
    # sum is not read as 0
    c = duckdb.connect()
    d = pd.DataFrame({"y": [1., 3., 1e200], "x": [1., 2., 1e200], "w": [1., 1., 0.], "t": [1., 1., 1e-300],
                      "n": [1., None, 1.], "nan": [1., np.nan, 1.], "u": [np.inf, -np.inf, 1.]})
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    c.execute("UPDATE d SET nan = CAST('NaN' AS DOUBLE) WHERE y = 3")
    for f in ("y ~ 1", "y ~ x"):
        R = XtX.design_matrix(f, c, table="d")
        M = XtX.design_matrix(f, d)
        for w in ("w", "t"):
            got = XtX.design_moments(R, "y", weights=w)
            want = XtX.design_moments(M, d["y"].to_numpy(), weights=d[w].to_numpy())
            for k in ("xtx", "xty", "yty", "tss"):
                np.testing.assert_allclose(got[k], want[k], rtol=1e-14, err_msg=f"{f} {w} {k}")
        for w in ("n", "nan"):
            got = XtX.design_moments(R, "y", weights=w)
            assert np.isnan(got["yty"]) and np.isnan(got["xty"]).all() and np.isnan(got["tss"])
    assert XtX.design_moments(XtX.design_matrix("y ~ 1", c, table="d"), "y", weights="w")["yty"] == 10.0
    mu = XtX.design_moments(XtX.design_matrix("y ~ 1", c, table="d"), "u")
    assert np.isnan(mu["xty"][0]) and mu["yty"] == np.inf
    c.close()


def test_design_moments_nonfinite_sums():
    # an arithmetic NaN in yty (Inf - Inf) is not a missing response: the mean and tss are finite; an overflowed
    # mean of finite responses gives tss Inf, an infinite response NaN, as in memory; an exact zero factor gives a
    # zero term (not (w x) y = Inf * 0)
    c = duckdb.connect()
    d = pd.DataFrame({"y": [1e200, 1e200], "v": [2., -1.], "b": [1e308, 1e308], "u": [1., np.inf],
                      "w": [1., 1.], "z": [0., 1.], "x": [1e200, 1.], "wz": [1e200, 1.]})
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    R = XtX.design_matrix("~ 1", c, table="d")
    M = XtX.design_matrix("~ 1", d)
    m = XtX.design_moments(R, "y", weights="v")
    assert np.isnan(m["yty"])
    assert m["tss"] == XtX.design_moments(M, d["y"].to_numpy(), weights=d["v"].to_numpy())["tss"]
    for w in (None, "w"):
        ww = None if w is None else d[w].to_numpy()
        assert XtX.design_moments(R, "b", weights=w)["tss"] == np.inf
        assert XtX.design_moments(M, d["b"].to_numpy(), weights=ww)["tss"] == np.inf
        assert np.isnan(XtX.design_moments(R, "u", weights=w)["tss"])
    Rx = XtX.design_matrix("z ~ x", c, table="d")
    np.testing.assert_array_equal(XtX.design_moments(Rx, "z", weights="wz")["xty"], [1., 1.])
    c.close()


def test_design_moments_extreme_product_in_range():
    # x z = 2^-1040 (subnormal, exact) times w = 2^1020 is 2^-20, as in memory (not w x first: Inf)
    c = duckdb.connect()
    d = pd.DataFrame({"z": [2.0**-1060], "x": [2.0**20], "w": [2.0**1020]})
    c.register("df", d)
    R = XtX.design_matrix("z ~ 0 + x", c, table="df")
    got = XtX.design_moments(R, "z", weights="w")["xty"]
    want = XtX.design_moments(XtX.design_matrix("z ~ 0 + x", d), d["z"].to_numpy(), weights=d["w"].to_numpy())["xty"]
    assert got[0] == 2.0**-20 and got[0] == want[0]
    c.close()


def test_design_moments_zero_weight_on_overflowing_interaction():
    # x u = Inf on finite factors: a zero weight gives NaN, as in memory (0 * Inf), not 0
    c = duckdb.connect()
    d = pd.DataFrame({"x": [1e200], "u": [1e200], "w": [0.0], "y": [1.0]})
    c.register("df", d)
    got = XtX.design_moments(XtX.design_matrix("y ~ 0 + x:u", c, table="df"), "y", weights="w")
    want = XtX.design_moments(XtX.design_matrix("y ~ 0 + x:u", d), d["y"].to_numpy(), weights=d["w"].to_numpy())
    for k in ("xtx", "xty"):
        assert np.isnan(np.asarray(got[k])).all() and np.isnan(np.asarray(want[k])).all()
    c.close()


def test_design_moments_empty_table_sums_are_zero():
    # a table emptied after the design: the sums of no rows are 0 (SQL NULL read as 0), not NaN; a NaN in the data
    # still makes its sums NaN
    c = duckdb.connect()
    c.execute("CREATE TABLE d (y DOUBLE, x DOUBLE, w DOUBLE, f VARCHAR)")
    c.execute("INSERT INTO d VALUES (1, 2, 1, 'a'), (2, 3, 2, 'b')")
    Rs = [XtX.design_matrix(f, c, table="d") for f in ("y ~ 1", "y ~ x", "y ~ x + f")]
    c.execute("DELETE FROM d")
    for R in Rs:
        m = XtX.design_moments(R, "y", weights="w")
        for k in ("xtx", "xty", "yty", "n", "sumw", "sumy"):
            assert np.all(np.asarray(m[k]) == 0.0), k
    c.execute("INSERT INTO d VALUES (CAST('NaN' AS DOUBLE), 2.0, 1.0, 'a')")
    m = XtX.design_moments(Rs[0], "y", weights="w")
    assert m["n"] == 1.0 and np.isnan(m["xty"][0]) and np.isnan(m["yty"])
    c.close()


def test_design_moments_infinite_weight_on_underflowing_product():
    # x x = 0 (underflow) with w = Inf: weight first, (w x) x = Inf, as in memory (not 0 * Inf = NaN)
    c = duckdb.connect()
    d = pd.DataFrame({"x": [1e-200], "w": [np.inf], "y": [1e-200]})
    c.register("df", d)
    got = XtX.design_moments(XtX.design_matrix("y ~ 0 + x", c, table="df"), "y", weights="w")
    want = XtX.design_moments(XtX.design_matrix("y ~ 0 + x", d), d["y"].to_numpy(), weights=d["w"].to_numpy())
    for k in ("xtx", "xty", "yty"):
        assert np.array_equal(np.asarray(got[k]), np.asarray(want[k])), k
    assert got["xtx"][0, 0] == np.inf
    c.close()


def test_design_moments_design_column_rounded_to_zero():
    # a = b = 2^-600: a:b is 0 in memory, so X'Wy is 0 with y = 2^800, w = 2^-100 (not a b y w = 2^-500)
    c = duckdb.connect()
    d = pd.DataFrame({"a": [2.0**-600], "b": [2.0**-600], "y": [2.0**800], "w": [2.0**-100]})
    c.register("df", d)
    got = XtX.design_moments(XtX.design_matrix("y ~ 0 + a:b", c, table="df"), "y", weights="w")
    want = XtX.design_moments(XtX.design_matrix("y ~ 0 + a:b", d), d["y"].to_numpy(), weights=d["w"].to_numpy())
    assert got["xty"][0] == 0.0 and want["xty"][0] == 0.0 and got["xtx"][0, 0] == 0.0
    c.close()
