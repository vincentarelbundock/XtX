"""Extreme and missing weights of remote designs, and blocks compressed by design_fuse(compress=True)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, moments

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


def _close(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.abs(a - b).max() <= RTOL * max(np.abs(b).max(), 1e-300)



@pytest.mark.parametrize("formula", ["~ x", "~ x + f"])
def test_grouped_missing_weight_masks_its_group(formula):
    # (xtx#zjkm: a missing weight, NULL or NaN, makes only the sums and means of its own group missing; the
    # weights of group b sum to zero, which is not missing.)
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
        D = design_matrix(formula, c, table="d")
        wv = d["w"].to_numpy() * scale
        wv[miss] = np.nan
        bad = set(d["g"][miss])
        for wsql in (expr, "w2"):  # an expression, a column
            for stat in ("sum", "mean"):
                r = XtX.design_statistic(D, stat, by="g", weights=wsql)
                e = XtX.design_statistic(L, stat, by=d["g"], weights=wv)
                assert list(r.index) == list(e.index)
                np.testing.assert_allclose(r.to_numpy(), e.to_numpy(), rtol=1e-12, equal_nan=True)
                if stat == "sum":
                    assert np.isnan(r.to_numpy()).any(axis=1).tolist() == [k in bad for k in r.index]
            assert np.isnan(XtX.design_statistic(D, "sum", weights=wsql)).all() == bool(miss)
    c.close()


def test_cell_weight_sums_that_overflow_fall_back_to_the_rows():
    # (xtx#sdv5) two equal rows, x = 1e-200, w = 1e308: a cell's weight sum is Inf, the rows' products are not
    d = pd.DataFrame({"x": [1e-200, 1e-200], "w": [1e308, 1e308], "y": [1.0, 1.0]})
    c = duckdb.connect()
    c.register("d", d)
    M = design_matrix("y ~ 0 + x", d)
    want = moments(M, d["y"].to_numpy(), weights=d["w"].to_numpy())
    wsum = XtX.design_statistic(M, "sum", weights=d["w"].to_numpy())
    D = design_matrix("y ~ 0 + x", c, table="d")
    got = moments(D, "y", weights="w")
    np.testing.assert_allclose(got["xtx"], want["xtx"], rtol=1e-14)
    np.testing.assert_allclose(got["xty"], want["xty"], rtol=1e-14)
    np.testing.assert_allclose(XtX.design_statistic(D, "sum", weights="w"), wsum, rtol=1e-14)
    assert np.isclose(want["xtx"][0, 0], 2e-92, rtol=1e-14) and np.isfinite(wsum).all()
    c.close()


def test_row_products_that_overflow_take_the_rows():
    # (Roborev 1320) x = 4, w = 1e308 and -8e307 in one cell: opposite infinities by rows (NaN), 8e307 by the
    # cell; x = 1e-100, w = 1e220, y = +-1e100: w y = +-Inf by the cell (NaN), X'Wy = 0 by rows
    d5 = pd.DataFrame({"x": [4.0, 4.0], "w": [1e308, -8e307], "g": ["a", "a"], "y": [1.0, 2.0]})
    d6 = pd.DataFrame({"x": [1e-100, 1e-100], "w": [1e220, 1e220], "y": [1e100, -1e100]})
    c = duckdb.connect()
    c.register("d5", d5)
    c.register("d6", d6)
    D = design_matrix("y ~ 0 + x", c, table="d5")
    for r in (XtX.design_statistic(D, "sum", weights="w"), XtX.design_statistic(D, "sum", by="g", weights="w"),
              XtX.design_statistic(D, "mean", by="g", weights="w")):
        assert np.isnan(np.asarray(r, dtype=float)).all()
    D = design_matrix("y ~ 0 + x", c, table="d6")
    with XtX.design_fuse() as out:
        out.output(xty=(D * D.column("w")).T @ D.column("y"))
    assert out["xty"][0] == 0.0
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
        A = D.T @ (w[:, None] * D)
        beta = np.linalg.solve(A, D.T @ (w * y))
        e = y - D @ beta
        scores = group.T @ ((w * e) * D)
        out.output(beta=beta, plain=D.crossprod(), rss=(e**2).sum(), n=D.n,
                   rhs=D.T @ XtX.column_stack([y, z]), yz=y @ z,
                   meat=D.T @ (((w * e)**2)[:, None] * D), cluster=scores.T @ scores,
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
