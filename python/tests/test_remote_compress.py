"""Compressed queries of remote designs (XtX._remote_compress): products from the cells."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, moments
from XtX import gram_diagonal
from XtX import _remote_compress as RC

duckdb = pytest.importorskip("duckdb")

RTOL = 1e-12


def _frame(n=3000, seed=2):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "y": rng.normal(size=n), "y2": rng.normal(size=n), "w": rng.uniform(0.5, 2.0, size=n),
        "f": rng.choice(list("abcd"), size=n), "h": rng.choice(list("uvw"), size=n),
        "k": rng.integers(1, 4, size=n).astype(float), "m": rng.integers(0, 3, size=n).astype(float),
        "g": rng.integers(0, 3, size=n), "cont": rng.normal(size=n),
    })
    for i in range(1, 10):
        d[f"x{i}"] = rng.integers(0, 2, size=n).astype(float)
    return d


@pytest.fixture
def con():
    c = duckdb.connect()
    d = _frame()
    c.register("__t", d)
    c.execute("CREATE TABLE d AS SELECT * FROM __t")
    yield c
    c.close()


def _compressed(log):
    return any("AS MATERIALIZED" in q for q in log)


def _close(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.abs(a - b).max() <= RTOL * max(np.abs(b).max(), 1e-300)


FORMULAS = ["y ~ k + m + f", "y ~ f * k + h:m", "y ~ f * h * k", "y ~ 0 + f:k + m", "y ~ k + m + I(k * m) + k:f",
            "y ~ np.log(k) + f * m"]


@pytest.mark.parametrize("formula", FORMULAS)
def test_compressed_products_equal_uncompressed(con, formula):
    A = design_matrix(formula, con, table="d", compress=False)
    B = design_matrix(formula, con, table="d", compress=True)
    for w in (None, "w"):
        a = A.crossprod(weights=w)
        assert not _compressed(A._log[-1:])
        B._log.clear()
        b = B.crossprod(weights=w)
        assert _compressed(B._log)
        _close(b, a)
        assert np.array_equal(b, b.T)
    _close(B.T @ ["y", "y2"], A.T @ ["y", "y2"])
    _close(B.T @ "y", A.T @ "y")
    _close(B.sum(weights="w"), A.sum(weights="w"))
    _close(B.mean(), A.mean())
    _close(XtX.design_statistic(B, "mean", by="g", weights="w").to_numpy(), XtX.design_statistic(A, "mean", by="g", weights="w").to_numpy())
    _close(XtX.design_statistic(B, "sum", by="g").to_numpy(), XtX.design_statistic(A, "sum", by="g").to_numpy())
    mb, ma = B._moments(["y"], "w", True), A._moments(["y"], "w", True)
    for key in ("xtx", "xty", "yty", "n", "sumw"):
        _close(mb[key], ma[key])


def test_mode_never_and_values(con):
    D = design_matrix("y ~ f + k", con, table="d", compress="never")
    D._log.clear()
    D.crossprod()
    assert not _compressed(D._log)
    D.compress = "always"
    D._log.clear()
    D.crossprod()
    assert _compressed(D._log)
    with pytest.raises(ValueError):
        design_matrix("y ~ f", con, table="d", compress="sometimes")


def test_mode_option_and_design(con):
    # `compress=None` (the default) is the option `remote_compress`, read when the product runs; another value
    # is the mode of that design, whatever the option, and of the designs filtered from it
    D = design_matrix("y ~ f + k", con, table="d")
    A = design_matrix("y ~ f + k", con, table="d", compress="always")
    N = design_matrix("y ~ f + k", con, table="d", compress=False)
    assert D.compress is None and A.compress is True and N.compress is False
    assert D.filter(D.column("k") > 0).compress is None and A.filter(A.column("k") > 0).compress is True

    def compresses(X):
        X._log.clear()
        X.crossprod()
        return _compressed(X._log)

    old = XtX.options(remote_compress=None)
    try:
        for mode, expected in (("auto", False), (True, True), (False, False), ("always", True), ("never", False)):
            XtX.options(remote_compress=mode)
            assert compresses(D) is expected, mode
            assert compresses(A) and not compresses(N), mode
            assert compresses(D.filter(D.column("k") > 0)) is expected, mode
        with pytest.raises(ValueError, match="remote_compress"):
            XtX.options(remote_compress="sometimes")
    finally:
        XtX.options(**old)
    gram_diagonal(D)  # (its scan is never compressed, and leaves the mode of the design as it was)
    assert D.compress is None


def test_always_declines_when_rows_are_distinct(con):
    # the trial finds as many cells as rows: no cell comes back and the ordinary scan follows
    A = design_matrix("y ~ f + cont", con, table="d", compress=False)
    B = design_matrix("y ~ f + cont", con, table="d", compress=True)
    assert B.p > 0  # resolve factor levels before measuring scans
    B._log.clear()
    b = B.crossprod()
    assert _compressed(B._log) and len(B._log) == 2  # the trial, then the ordinary scan
    _close(b, A.crossprod())


def test_auto_takes_compression_on_few_distinct_rows_and_declines_on_many(con):
    rng = np.random.default_rng(5)
    c = rng.integers(0, 3, size=5000)
    d2 = pd.DataFrame({"y": rng.normal(size=5000), "f": rng.choice(list("abc"), size=5000),
                       **{f"x{i}": (c * i).astype(float) for i in range(1, 9)}})
    con.register("__t2", d2)
    con.execute("CREATE TABLE d2 AS SELECT * FROM __t2")
    few = "y ~ " + " + ".join(f"x{i}" for i in range(1, 9)) + " + f"
    D = design_matrix(few, con, table="d2", compress="auto")
    assert D.p > 0  # resolve factor levels before measuring scans
    D._log.clear()
    b = D.crossprod()
    assert any("approx_count_distinct" in q for q in D._log)
    assert _compressed(D._log) and len(D._log) == 3  # the sample, the estimate, the compressed scan
    _close(b, design_matrix(few, con, table="d2", compress=False).crossprod())
    # many distinct rows: a continuous column among the numeric ones; the sample says no, with no GROUP BY
    many = "y ~ " + " + ".join(f"x{i}" for i in range(1, 8)) + " + cont + f"
    M = design_matrix(many, con, table="d", compress="auto")
    M._log.clear()
    M.crossprod()
    assert not _compressed(M._log)
    assert any("TABLESAMPLE" in q for q in M._log)
    # fewer than 8 numeric columns: no decision query at all
    N = design_matrix("y ~ x1 + f", con, table="d", compress="auto")
    N._log.clear()
    N.crossprod()
    assert not _compressed(N._log) and not any("approx_count_distinct" in q for q in N._log)
    # column sums are never compressed by "auto"
    D._log.clear()
    D.sum()
    assert not _compressed(D._log)


def test_ratio_and_max_options(con):
    rng = np.random.default_rng(5)
    c = rng.integers(0, 3, size=5000)
    d2 = pd.DataFrame({"y": rng.normal(size=5000), "f": rng.choice(list("abc"), size=5000),
                       **{f"x{i}": (c * i).astype(float) for i in range(1, 9)}})
    con.register("__t2", d2)
    con.execute("CREATE TABLE d2 AS SELECT * FROM __t2")
    few = "y ~ " + " + ".join(f"x{i}" for i in range(1, 9)) + " + f"
    D = design_matrix(few, con, table="d2")
    old = XtX.options()
    try:
        XtX.options(remote_compress="auto")
        D._log.clear()
        D.crossprod()
        assert _compressed(D._log)
        XtX.options(remote_compress_max=5)
        D3 = design_matrix(few, con, table="d2")
        D3.crossprod()
        assert not _compressed(D3._log)
        XtX.options(remote_compress_max=1e6, remote_compress_ratio=1e-9)
        D2 = design_matrix(few, con, table="d2")
        D2.crossprod()
        assert not _compressed(D2._log[-1:])
        # the options are read when the product runs: the design built first follows them
        D._log.clear()
        D.crossprod()
        assert not _compressed(D._log)
        XtX.options(remote_compress_ratio=None)
        D._log.clear()
        D.crossprod()
        assert _compressed(D._log)
    finally:
        XtX.options(**old)


def test_missing_values_dropped(con):
    con.execute("UPDATE d SET k = NULL WHERE rowid % 17 = 0")
    A = design_matrix("y ~ f + k", con, table="d", compress=False)
    B = design_matrix("y ~ f + k", con, table="d", compress=True)
    _close(B.crossprod(), A.crossprod())
    assert B.n == A.n


def test_estimate_statements_equal_r(con):
    # (the statements of R's compression estimate for the same table: see the 0hc1 report; the core writes both)
    from XtX import _core

    sample, patterns = _core.sql_estimate(None, "SELECT * FROM d", '"d"', 3000.0, ["cont"], "TRUE", ["cont", "f"], [])
    assert sample == 'SELECT COUNT(*) AS n, approx_count_distinct(s.cont) AS d1 FROM "d" AS s TABLESAMPLE 10000 ROWS WHERE TRUE'
    assert patterns.startswith("SELECT COUNT(*) AS n, approx_count_distinct(hash(")



@pytest.mark.parametrize("compress", [False, True, "auto"])
@pytest.mark.parametrize("formula", ["~ x", "~ x + f"])
def test_grouped_missing_weight_masks_its_group(compress, formula):
    # (xtx#zjkm: a missing weight, NULL or NaN, makes only the sums and means of its own group missing; the
    # weights of group b sum to zero, which is not missing. Few cells, 12 for 18 rows, so that True compresses.)
    d = pd.DataFrame({"id": np.arange(18), "g": list("cba") * 6, "x": [1.0, 1, 1, 2, 2, 2] * 3, "f": ["u"] * 9 + ["v"] * 9})
    d["w"] = (d["id"] % 4 + 1).astype(float)
    d.loc[17, "w"] = -12.0
    c = duckdb.connect()
    c.register("__t", d)
    L = design_matrix(formula, d)
    cases = [("CASE WHEN id = 4 THEN NULL ELSE w END", 1, [4]),                 # group b, a SQL NULL
             ("CASE WHEN id IN (0, 6) THEN 'NaN'::DOUBLE ELSE w END", 1, [0, 6]),  # group c, two NaN
             ("CASE WHEN id IN (2, 4) THEN NULL ELSE w END", 1, [2, 4]),         # groups a and b
             ("w * 2", 2, [])]                                                    # none missing
    for expr, scale, miss in cases:
        c.execute(f"CREATE OR REPLACE TABLE d AS SELECT id, g, x, f, {expr} AS w2, w FROM __t ORDER BY x DESC")
        D = design_matrix(formula, c, table="d", compress=compress)
        wv = d["w"].to_numpy() * scale
        wv[miss] = np.nan
        bad = set(d["g"][miss])
        for wsql in (expr, "w2"):  # an expression, a column
            for stat in ("sum", "mean"):
                D._log.clear()
                r = XtX.design_statistic(D, stat, by="g", weights=wsql)
                if compress is True:
                    assert _compressed(D._log)
                e = XtX.design_statistic(L, stat, by=d["g"], weights=wv)
                assert list(r.index) == list(e.index)
                np.testing.assert_allclose(r.to_numpy(), e.to_numpy(), rtol=1e-12, equal_nan=True)
                if stat == "sum":
                    assert np.isnan(r.to_numpy()).any(axis=1).tolist() == [k in bad for k in r.index]
            assert np.isnan(XtX.design_statistic(D, "sum", weights=wsql)).all() == bool(miss)
    c.close()


def test_cell_weight_sums_that_overflow_fall_back_to_the_rows():
    # (xtx#sdv5) two equal rows, x = 1e-200, w = 1e308: a cell's weight sum is Inf, the rows' products are not;
    # compressed products and column sums take the ordinary scan
    d = pd.DataFrame({"x": [1e-200, 1e-200], "w": [1e308, 1e308], "y": [1.0, 1.0]})
    c = duckdb.connect()
    c.register("d", d)
    M = design_matrix("y ~ 0 + x", d)
    want = moments(M, d["y"].to_numpy(), weights=d["w"].to_numpy())
    wsum = XtX.design_statistic(M, "sum", weights=d["w"].to_numpy())
    for compress in (False, True):
        D = design_matrix("y ~ 0 + x", c, table="d", compress=compress)
        got = moments(D, "y", weights="w")
        np.testing.assert_allclose(got["xtx"], want["xtx"], rtol=1e-14)
        np.testing.assert_allclose(got["xty"], want["xty"], rtol=1e-14)
        np.testing.assert_allclose(XtX.design_statistic(D, "sum", weights="w"), wsum, rtol=1e-14)
    assert np.isclose(want["xtx"][0, 0], 2e-92, rtol=1e-14) and np.isfinite(wsum).all()
    c.close()


def test_parts_use_the_contrast_of_a_single_factor_without_a_copy(con):
    # (xtx#1qr7) a term with one factor uses its contrast table as is (no Kronecker copy); products unchanged
    A = design_matrix("y ~ f + k + f:h", con, table="d", compress=False)
    B = design_matrix("y ~ f + k + f:h", con, table="d", compress=True)
    terms = [t for t in B._structure.terms if t.count]
    for t, part in zip(terms, RC._parts(B)):
        fs = [c for c in t.components if c.kind == "f"]
        if len(fs) == 1:  # (an index map, xtx#1qr7, or the table)
            if fs[0].cmap is not None:
                assert np.shares_memory(part[4][0], fs[0].cmap)
            else:
                assert np.shares_memory(part[4], fs[0].contrast)
    B._log.clear()
    np.testing.assert_allclose(B.crossprod(), A.crossprod(), rtol=RTOL)
    assert _compressed(B._log)
    np.testing.assert_allclose(moments(B, "y", weights="w")["xtx"],
                               moments(A, "y", weights="w")["xtx"], rtol=RTOL)


def test_row_products_that_overflow_take_the_rows():
    # (Roborev 1320) x = 4, w = 1e308 and -8e307 in one cell: opposite infinities by rows (NaN), 8e307 by the
    # cell; x = 1e-100, w = 1e220, y = +-1e100: w y = +-Inf by the cell (NaN), X'Wy = 0 by rows
    d5 = pd.DataFrame({"x": [4.0, 4.0], "w": [1e308, -8e307], "g": ["a", "a"], "y": [1.0, 2.0]})
    d6 = pd.DataFrame({"x": [1e-100, 1e-100], "w": [1e220, 1e220], "y": [1e100, -1e100]})
    c = duckdb.connect()
    c.register("d5", d5)
    c.register("d6", d6)
    for compress in (False, True):
        D = design_matrix("y ~ 0 + x", c, table="d5", compress=compress)
        for r in (XtX.design_statistic(D, "sum", weights="w"), XtX.design_statistic(D, "sum", by="g", weights="w"),
                  XtX.design_statistic(D, "mean", by="g", weights="w")):
            assert np.isnan(np.asarray(r, dtype=float)).all(), compress
        D = design_matrix("y ~ 0 + x", c, table="d6", compress=compress)
        with XtX.design_fuse() as out:
            out.output(xty=(D * D.column("w")).T @ D.column("y"))
        assert out["xty"][0] == 0.0, compress
    c.close()


def test_compressed_block(con):
    D = design_matrix("y ~ k * f", con, table="d")
    y, w, z = [D.column(name) for name in ("y", "w", "y2")]
    group = XtX.design_groups(D, "g")
    frame = _frame()
    x = np.asarray(design_matrix("y ~ k * f", frame))
    assert D.p == x.shape[1]
    D._log.clear()
    with XtX.design_fuse(compress=True) as out:
        A = D.crossprod(weights=w)
        beta = np.linalg.solve(A, D.T @ (w * y))
        e = y - D @ beta
        scores = group.T @ ((w * e) * D)
        out.output(beta=beta, plain=D.crossprod(), rss=(e**2).sum(), n=D.n,
                   rhs=D.T @ XtX.column_stack([y, z]), yz=y @ z,
                   meat=D.crossprod(weights=(w * e)**2), cluster=scores.T @ scores,
                   other=D.T @ z, mixed=((e + z)**3 * w).sum())
    assert len(D._log) == 1 and "GROUP BY" in D._log[0]
    y, w, z = [frame[name].to_numpy() for name in ("y", "w", "y2")]
    beta = np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (w * y))
    e = y - x @ beta
    scores = np.zeros((3, x.shape[1]))
    np.add.at(scores, frame.g, (w * e)[:, None] * x)
    _close(out["beta"], beta)
    assert out["n"] == len(x)
    _close(out["rhs"], x.T @ np.column_stack([y, z]))
    _close(out["yz"], y @ z)
    _close(out["plain"], x.T @ x)
    _close(out["rss"], e @ e)
    _close(out["meat"], x.T @ ((w * e)[:, None]**2 * x))
    _close(out["cluster"], scores.T @ scores)
    _close(out["other"], x.T @ z)
    _close(out["mixed"], np.sum((e + z)**3 * w))


def test_compressed_block_errors(con):
    D = design_matrix("y ~ k", con, table="d")
    y = D.column("y")
    with pytest.raises(NotImplementedError, match="individual row"), XtX.design_fuse(compress=True) as out:
        out.output(rows=y**2)
    with pytest.raises(NotImplementedError, match="power"), XtX.design_fuse(compress=True) as out:
        out.output(norm=(y**0.5).sum())
    old = XtX.options()
    try:
        XtX.options(remote_compress_max=1)
        with pytest.raises(ValueError, match="Too many cells"), XtX.design_fuse(compress=True) as out:
            out.output(A=D.crossprod())
    finally:
        XtX.options(**old)


def test_compressed_missing_and_inspection(con):
    con.execute("UPDATE d SET y = NULL WHERE rowid = 0")
    D = design_matrix("~ k", con, table="d")
    with pytest.raises(NotImplementedError, match="missing"), XtX.design_fuse(compress=True) as out:
        out.output(b=D.T @ D.column("y"))
    with XtX.design_fuse(compress=True) as out:
        gram = D.crossprod()
        report = out.explain(gram, details=True, analyze=True)
        out.output(gram=gram)
    assert len(report["statements"]) == 1
    assert "block compression" in report["optimizations"]
    _close(out["gram"], D.crossprod())


def test_compressed_cholesky(con):
    D = design_matrix("y ~ k + m", con, table="d")
    y = D.column("y")
    with XtX.design_fuse(compress=True) as out:
        L = np.linalg.cholesky(D.crossprod())
        beta = np.linalg.solve(L.T, np.linalg.solve(L, D.T @ y))
        out.output(beta=beta, rss=((y - D @ beta)**2).sum())
    x = np.asarray(design_matrix("y ~ k + m", _frame()))
    target = _frame().y.to_numpy()
    _close(out["beta"], np.linalg.solve(x.T @ x, x.T @ target))
    _close(out["rss"], np.sum((target - x @ out["beta"])**2))
