"""Extreme and missing weights of remote designs, and explicit DuckDB cell totals."""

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
    xty = (D * D.column("w")).T @ D.column("y")
    assert xty[0] == 0.0
    with pytest.raises(ValueError, match="non-finite"):
        XtX.design_cells(D, wy=D.column("w") * D.column("y"))
    c.close()


def test_cell_products_and_cluster_scores(con):
    D = design_matrix("y ~ k * f", con, table="d")
    y, w, z = [D.column(name) for name in ("y", "w", "y2")]
    frame = _frame()
    x = np.asarray(design_matrix("y ~ k * f", frame))
    assert D.p == x.shape[1]
    D._log.clear()
    v = y + z
    cells = XtX.design_cells(
        D, by="g", y=y, z=z, yy=y*y, yz=y*z, w=w, wy=w*y,
        ww=w*w, wwy=w*w*y, wwyy=(w*y)**2, wv=w*v, wvv=w*v**2, wvvv=w*v**3)
    assert len(D._log) == 1 and "GROUP BY" in D._log[0]
    X, n, t, group = (cells[key] for key in ("X", "n", "totals", "by"))
    assert X.shape == (frame.groupby(["k", "f", "g"]).ngroups, x.shape[1])
    assert n.shape == group.shape == (len(X),) and n.sum() == D.n == len(x)
    assert all(col.shape == n.shape for col in t.values())

    # Fit on cells. The fitted value is constant within a cell, but y
    # and w can vary. Expand each residual polynomial using its totals.
    gram = X.T @ (t["w"][:, None] * X)
    estimate = np.linalg.solve(gram, X.T @ t["wy"])
    fit = X @ estimate
    rss = (t["yy"] - 2 * fit * t["y"] + fit**2 * n).sum()
    weight = t["wwyy"] - 2 * fit * t["wwy"] + fit**2 * t["ww"]
    mixed = (t["wvvv"] - 3 * fit * t["wvv"] + 3 * fit**2 * t["wv"] - fit**3 * t["w"]).sum()
    cluster = np.zeros((3, X.shape[1]))
    np.add.at(cluster, group, (t["wy"] - fit * t["w"])[:, None] * X)
    assert len(D._log) == 1

    y, w, z = [frame[name].to_numpy() for name in ("y", "w", "y2")]
    beta = np.linalg.solve(x.T @ (w[:, None] * x), x.T @ (w * y))
    e = y - x @ beta
    scores = np.zeros((3, x.shape[1]))
    np.add.at(scores, frame.g, (w * e)[:, None] * x)
    _close(estimate, beta)
    _close(X.T @ np.column_stack([t["y"], t["z"]]), x.T @ np.column_stack([y, z]))
    _close(t["yz"].sum(), y @ z)
    _close(X.T @ (n[:, None] * X), x.T @ x)
    _close(rss, e @ e)
    _close(X.T @ (weight[:, None] * X), x.T @ ((w * e)[:, None]**2 * x))
    _close(cluster, scores)
    _close(cluster.T @ cluster, scores.T @ scores)
    _close(X.T @ t["z"], x.T @ z)
    _close(mixed, np.sum((e + z)**3 * w))


def test_cell_errors(con):
    D = design_matrix("~ k", con, table="d")
    other = design_matrix("~ k", con, table="d")
    y = D.column("y")
    with pytest.raises(TypeError, match="unscaled DuckDB"):
        XtX.design_cells(y * D)
    with pytest.raises(TypeError, match="unscaled DuckDB"):
        XtX.design_cells(design_matrix("~ k", _frame()))
    for invalid in (1, np.ones(3), other.column("y"), XtX.column_stack([y, y])):
        with pytest.raises(TypeError, match="single remote column"):
            XtX.design_cells(D, y=invalid)
    for bad_key in ("abs(g)", "unknown", y):
        with pytest.raises(ValueError, match="by must name"):
            XtX.design_cells(D, by=bad_key)
    old = XtX.options(remote_compress_max=3)
    try:
        assert len(XtX.design_cells(D)["n"]) == 3
        with pytest.raises(ValueError, match="Too many cells"):
            XtX.design_cells(D, by="g")
        XtX.options(remote_compress_max=0)
        with pytest.raises(ValueError, match="positive finite integer"):
            XtX.design_cells(D)
    finally:
        XtX.options(**old)


def test_cell_missing_and_counts(con):
    con.execute("UPDATE d SET y = NULL, g = NULL WHERE rowid = 0")
    D = design_matrix("~ k", con, table="d")
    with pytest.raises(ValueError, match="missing"):
        XtX.design_cells(D, y=D.column("y"))
    with pytest.raises(ValueError, match="missing"):
        XtX.design_cells(D, by="g")
    D._log.clear()
    cells = XtX.design_cells(D)
    assert len(D._log) == 1 and "GROUP BY" in D._log[0]
    assert cells["by"] is None and cells["totals"] == {}
    X = cells["X"]
    _close(X.T @ (cells["n"][:, None] * X), D.crossprod())
    empty = D.filter(D.column("k") < 0)
    with pytest.raises(ValueError, match="empty"):
        XtX.design_cells(empty)


def test_cell_cholesky(con):
    D = design_matrix("y ~ k + m", con, table="d")
    y = D.column("y")
    cells = XtX.design_cells(D, y=y, yy=y**2)
    X, n, t = cells["X"], cells["n"], cells["totals"]
    L = np.linalg.cholesky(X.T @ (n[:, None] * X))
    beta = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ t["y"]))
    fit = X @ beta
    x = np.asarray(design_matrix("y ~ k + m", _frame()))
    target = _frame().y.to_numpy()
    _close(beta, np.linalg.solve(x.T @ x, x.T @ target))
    _close((t["yy"] - 2 * fit * t["y"] + fit**2 * n).sum(), np.sum((target - x @ beta)**2))


def test_cells_interactions_and_scales(con):
    d = _frame()
    formula = "~ k * f * h"
    D = design_matrix(formula, con, table="d")
    w, y = D.column("w"), D.column("y")
    cells = XtX.design_cells(D, by="f", squared=w*w, scaled=w*y, root=np.sqrt(w))
    X, t = cells["X"], cells["totals"]
    scaled = d.w.to_numpy()[:, None] * np.asarray(design_matrix(formula, d))
    _close(X.T @ (t["squared"][:, None] * X), scaled.T @ scaled)
    _close(X.T @ t["scaled"], scaled.T @ d.y.to_numpy())
    for key, rows in d.groupby("f"):
        _close(t["root"][cells["by"] == key].sum(), np.sqrt(rows.w).sum())


def test_cell_group_exact_values(con):
    con.execute("CREATE TABLE exact_keys AS SELECT 100000000000000000000::HUGEINT + i AS g FROM range(2) t(i)")
    D = design_matrix("~ 1", con, table="exact_keys")
    cells = XtX.design_cells(D, by="g")
    assert sorted(cells["by"]) == [10**20, 10**20 + 1]
    np.testing.assert_array_equal(cells["X"], np.ones((2, 1)))
