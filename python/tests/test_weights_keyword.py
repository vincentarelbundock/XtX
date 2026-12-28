"""Row weights are the keyword-only argument `weights=` (R's `crossprod(D, w)` is `D.T @ w` in Python)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import moments


def _data(n=7):
    rng = np.random.default_rng(3)
    return pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n),
                         "g": list("abcabca")[:n], "w": [2.0, -1.0, 0.0, 0.5, 3.0, -0.25, 1.0][:n]})


def _wgram(X, w):
    return X.T @ np.diag(w) @ X


def test_positional_and_old_name_weights_raise():
    d = _data()
    D = XtX.design_matrix("y ~ x + g", d)
    w, y = d["w"].to_numpy(), d["y"].to_numpy()
    calls = [lambda: D.crossprod(w), lambda: D.crossprod(w=w),
             lambda: XtX.design_products(D, None, None, y, outputs="xty"),
             lambda: XtX.design_products(D, y=y, weights=w, outputs="xtwy"),
             lambda: XtX.design_statistic(D, "sum", None, w), lambda: XtX.design_statistic(D, "sum", w=w),
             lambda: D.sum(0, w), lambda: D.mean(0, w)]
    for call in calls:
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("formula", ["y ~ x + g", "y ~ 0 + x", "y ~ x"])
def test_crossprod_weights_is_weighted_gram(formula):
    d = _data()
    D = XtX.design_matrix(formula, d)
    X = np.asarray(D)
    assert X.shape[0] == 7 and X.shape[1] != X.shape[0]
    for w in (d["w"].to_numpy(), np.zeros(7), -np.ones(7)):
        G = D.crossprod(weights=w)
        assert G.shape == (D.p, D.p)
        np.testing.assert_allclose(G, _wgram(X, w), atol=1e-12)
        np.testing.assert_allclose(moments(D, d["y"], weights=w)["xtx"], G, atol=1e-12)
    np.testing.assert_allclose(D.crossprod(), X.T @ X, atol=1e-12)
    # the transposed product of R's crossprod(D, w)
    np.testing.assert_allclose(D.T @ d["w"].to_numpy(), X.T @ d["w"].to_numpy(), atol=1e-12)


def test_crossprod_weights_scaled_design():
    d = _data()
    s = np.array([1.0, 2.0, 0.0, -1.5, 0.5, 3.0, 1.0])
    for formula in ("y ~ x + g", "y ~ 0 + x"):
        D = s * XtX.design_matrix(formula, d)
        X = np.asarray(D)
        w = d["w"].to_numpy()
        G = D.crossprod(weights=w)
        assert G.shape == (D.p, D.p)
        np.testing.assert_allclose(G, _wgram(X, w), atol=1e-12)


def test_weights_keyword_sums_and_statistics():
    d = _data()
    D = XtX.design_matrix("y ~ x + g", d)
    X, w = np.asarray(D), np.abs(d["w"].to_numpy()) + 0.5
    np.testing.assert_allclose(D.sum(weights=w), X.T @ w, atol=1e-12)
    np.testing.assert_allclose(D.mean(weights=w), X.T @ w / w.sum(), atol=1e-12)
    np.testing.assert_allclose(XtX.design_statistic(D, "mean", weights=w).to_numpy(), X.T @ w / w.sum(), atol=1e-12)
    m = moments(D, d["y"], weights=w)
    np.testing.assert_allclose(m["xty"], X.T @ (w * d["y"].to_numpy()), atol=1e-12)


def test_remote_crossprod_weights():
    duckdb = pytest.importorskip("duckdb")
    d = _data()
    con = duckdb.connect()
    con.register("d0", d)
    con.execute("CREATE TABLE d AS SELECT * FROM d0")
    try:
        for formula in ("y ~ x + g", "y ~ 0 + x"):
            R = XtX.design_matrix(formula, con, table="d")
            X = np.asarray(XtX.design_matrix(formula, d))
            w = d["w"].to_numpy()
            G = R.crossprod(weights="w")
            assert G.shape == (R.p, R.p)
            np.testing.assert_allclose(G, _wgram(X, w), atol=1e-12)
            lazy = R.column("w") * R.column("x")  # a lazy column of the design, signed
            np.testing.assert_allclose(R.crossprod(weights=lazy), _wgram(X, w * d["x"].to_numpy()), atol=1e-12)
            np.testing.assert_allclose(R.crossprod(weights="0 * w"), np.zeros((R.p, R.p)), atol=1e-12)
            np.testing.assert_allclose(moments(R, "y", weights="w")["xtx"], G, atol=1e-12)
            for call in (lambda: R.crossprod("w"), lambda: R.crossprod(w="w"),
                         lambda: XtX.design_products(R, None, None, "y", outputs="xty"),
                         lambda: XtX.design_products(R, y="y", weights="w", outputs="xtwy"),
                         lambda: XtX.design_statistic(R, "sum", w="w"), lambda: R.sum(0, "w")):
                with pytest.raises(TypeError):
                    call()
    finally:
        con.close()
