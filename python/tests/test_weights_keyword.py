"""Weighted products use row scaling. Sums and statistics have keyword-only weights."""


import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, moments


def _data(n=7):
    rng = np.random.default_rng(3)
    return pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n),
                         "g": list("abcabca")[:n], "w": [2.0, -1.0, 0.0, 0.5, 3.0, -0.25, 1.0][:n]})


def _wgram(X, w):
    return X.T @ np.diag(w) @ X


def _reject_weights(D, w):
    for value in (w, None):
        with pytest.raises(TypeError, match="weights"):
            D.crossprod(weights=value)
        with pytest.raises(TypeError, match="weights"):
            D.crossprod(D, **{"weights": value})


def test_positional_and_old_name_weights_raise():
    d = _data()
    D = design_matrix("y ~ x + g", d)
    w = d["w"].to_numpy()
    for obj in (D, D[:, [0, 2]], D - 2 * D, w[:, None] * D):
        _reject_weights(obj, w)
    calls = [lambda: D.crossprod(w), lambda: D.crossprod(w=w),
             lambda: XtX.gram_diagonal(D, w), lambda: XtX.gram_diagonal(D, w=w),
             lambda: XtX.design_statistic(D, "sum", None, w), lambda: XtX.design_statistic(D, "sum", w=w),
             lambda: D.sum(0, w), lambda: D.mean(0, w)]
    for call in calls:
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("formula", ["y ~ x + g", "y ~ 0 + x", "y ~ x"])
def test_row_scaled_gram(formula):
    d = _data()
    D = design_matrix(formula, d)
    X = np.asarray(D)
    assert X.shape[0] == 7 and X.shape[1] != X.shape[0]
    for w in (d["w"].to_numpy(), np.zeros(7), -np.ones(7)):
        G = D.T @ (w[:, None] * D)
        assert G.shape == (D.p, D.p)
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_allclose(G, _wgram(X, w), atol=1e-12)
        np.testing.assert_allclose(moments(D, d["y"], weights=w)["xtx"], G, atol=1e-12)
    np.testing.assert_allclose(D.crossprod(), X.T @ X, atol=1e-12)
    # the transposed product of R's crossprod(D, w)
    np.testing.assert_allclose(D.T @ d["w"].to_numpy(), X.T @ d["w"].to_numpy(), atol=1e-12)


def test_gram_of_scaled_design():
    d = _data()
    s = np.array([1.0, 2.0, 0.0, -1.5, 0.5, 3.0, 1.0])
    for formula in ("y ~ x + g", "y ~ 0 + x"):
        D = s * design_matrix(formula, d)
        X = np.asarray(D)
        w = d["w"].to_numpy()
        G = D.T @ (w[:, None] * D)
        assert G.shape == (D.p, D.p)
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_allclose(G, _wgram(X, w), atol=1e-12)


def test_dense_signed_gram_is_symmetric():
    rng = np.random.default_rng(624)
    x = rng.normal(size=(103, 12))
    w = rng.normal(size=len(x))
    w[::7] = 0
    D = XtX.from_array(x)
    G = D.T @ (w[:, None] * D)
    np.testing.assert_array_equal(G, G.T)
    np.testing.assert_allclose(G, x.T @ (w[:, None] * x), atol=1e-12)


def test_weights_keyword_sums_and_statistics():
    d = _data()
    D = design_matrix("y ~ x + g", d)
    X, w = np.asarray(D), np.abs(d["w"].to_numpy()) + 0.5
    np.testing.assert_allclose(D.sum(weights=w), X.T @ w, atol=1e-12)
    np.testing.assert_allclose(D.mean(weights=w), X.T @ w / w.sum(), atol=1e-12)
    np.testing.assert_allclose(XtX.design_statistic(D, "mean", weights=w), X.T @ w / w.sum(), atol=1e-12)
    m = moments(D, d["y"], weights=w)
    np.testing.assert_allclose(m["xty"], X.T @ (w * d["y"].to_numpy()), atol=1e-12)


def test_remote_row_scaled_gram():
    duckdb = pytest.importorskip("duckdb")
    d = _data()
    con = duckdb.connect()
    con.register("d0", d)
    con.execute("CREATE TABLE d AS SELECT * FROM d0")
    try:
        for formula in ("y ~ x + g", "y ~ 0 + x"):
            R = design_matrix(formula, con, table="d")
            X = np.asarray(design_matrix(formula, d))
            w = d["w"].to_numpy()
            _reject_weights(R, "w")
            _reject_weights(R.column("x")[:, None] * R, R.column("w"))
            G = R.T @ (R.column("w")[:, None] * R)
            assert G.shape == (R.p, R.p)
            np.testing.assert_array_equal(G, G.T)
            np.testing.assert_allclose(G, _wgram(X, w), atol=1e-12)
            lazy = R.column("w") * R.column("x")  # a lazy column of the design, signed
            np.testing.assert_allclose(R.T @ (lazy[:, None] * R), _wgram(X, w * d["x"].to_numpy()), atol=1e-12)
            np.testing.assert_allclose(R.T @ (R.column("0 * w")[:, None] * R), np.zeros((R.p, R.p)), atol=1e-12)
            np.testing.assert_allclose(moments(R, "y", weights="w")["xtx"], G, atol=1e-12)
            for call in (lambda: R.crossprod("w"), lambda: R.crossprod(w="w"),
                         lambda: XtX.gram_diagonal(R, "w"), lambda: XtX.gram_diagonal(R, w="w"),
                         lambda: XtX.design_statistic(R, "sum", w="w"), lambda: R.sum(0, "w")):
                with pytest.raises(TypeError):
                    call()
    finally:
        con.close()


def test_weights_near_1e200_are_symmetric_and_in_range():
    d = pd.DataFrame({"x": [1e200, 0.0, 0.0, 1.0], "z": [1e-200, 1.0, 2.0, 3.0], "f": list("abab")})
    w = np.array([1e200, 1.0, 1.0, 1.0])
    for terms in ("x + z", "x * f + z"):
        D = design_matrix(terms, d)
        j, k = list(D.columns).index("x"), list(D.columns).index("z")
        for G in (D.T @ (w[:, None] * D), D.T @ (w * D)):
            np.testing.assert_array_equal(G, G.T)
            np.testing.assert_allclose([G[j, k], G[k, k]], [1e200, 14.0], rtol=1e-15)
    X, Z = design_matrix("0 + x", d), design_matrix("0 + z", d)
    np.testing.assert_allclose(X.T @ (w[:, None] * Z), 1e200, rtol=1e-15)
    np.testing.assert_allclose(Z.T @ (w[:, None] * X), 1e200, rtol=1e-15)
