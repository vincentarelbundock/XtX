"""Gram blocks without the full Gram (xtx#3d4a), cross-Grams of two designs on the same rows, and Gram matrices per
group in one pass (xtx#qxxc), against dense references (as r/inst/tinytest/test_gram_blocks.R)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX._algebra import _gram_sel, _sel_pays


def mm(A, B):
    """A @ B without BLAS (0 * Inf gives NaN, as in the dense matrix)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    with np.errstate(all="ignore"):
        return (A[:, :, None] * B[None, :, :]).sum(axis=1)


def near(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=tol, atol=tol)


def same_na(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(np.isposinf(a), np.isposinf(b)) and np.array_equal(np.isneginf(a), np.isneginf(b))
    ok = np.isfinite(b)
    near(a[ok], b[ok])


@pytest.fixture(scope="module")
def case():
    rng = np.random.default_rng(42)
    n = 400
    d = pd.DataFrame({
        "x": rng.normal(size=n), "z": rng.uniform(0.5, 2, n),
        "f": pd.Categorical(rng.choice(list("abcdef"), n), categories=list("abcdefg")),  # "g" unused
        "h": rng.choice(list("pqr"), n), "k": rng.integers(1, 10, n),
        "g": rng.choice(list("uvws"), n, p=[0.7, 0.2, 0.08, 0.02]),
    })
    D = XtX.design_matrix("~ x * f + np.log(z) + h", d, ensure_full_rank=True)
    X = np.asarray(D)
    w = rng.uniform(-1, 2, n)
    return d, D, X, w


I = [3, 1, 3, -1, 8]  # request order, a repeat
J = [2, -1, 5, 5, 1]


def cols(p, c):
    return np.array([k % p for k in c])


# ---------------------------------------------------------------------------
# A. Blocks of one design
# ---------------------------------------------------------------------------

def test_blocks(case):
    d, D, X, w = case
    p = X.shape[1]
    a, b = cols(p, I), cols(p, J)
    near(D[:, a].crossprod(), X[:, a].T @ X[:, a])
    near(D[:, a].crossprod(D[:, b]), X[:, a].T @ X[:, b])
    near(D[:, a].T @ D[:, b], X[:, a].T @ X[:, b])
    near(D[:, a].crossprod(D[:, b], weights=w), X[:, a].T @ (w[:, None] * X[:, b]))
    near(D[:, a].crossprod(D), X[:, a].T @ X)
    near(D.crossprod(D[:, b]), X.T @ X[:, b])
    near(D[:, ["x", "f[T.b]", "x"]].crossprod(), X[:, [1, 2, 1]].T @ X[:, [1, 2, 1]])
    # the kernel itself (the dispatch picks the full product for this narrow design)
    near(_gram_sel(D, a), X[:, a].T @ X[:, a])
    near(_gram_sel(D, a, None, b), X[:, a].T @ X[:, b])
    near(_gram_sel(D, None, None, b), X.T @ X[:, b])
    near(_gram_sel(D * w, a), X[:, a].T @ (w[:, None] ** 2 * X[:, a]))
    near(_gram_sel(D, a, D * w, b), X[:, a].T @ (w[:, None] * X[:, b]))
    assert D[:, []].crossprod().shape == (0, 0)
    assert _gram_sel(D, np.zeros(0, dtype=int), None, b).shape == (0, len(b))


def test_blocks_representations(case):
    d, D, X, w = case
    p = X.shape[1]
    a, b = cols(p, I), cols(p, J)
    Jc = D.with_data(d.assign(x=d.x + 1)) - D
    Xc = np.asarray(D.with_data(d.assign(x=d.x + 1))) - X
    near(Jc[:, a].crossprod(Jc[:, b]), Xc[:, a].T @ Xc[:, b])
    near((2 * Jc)[:, a].crossprod(Jc[:, b], weights=w), 2 * Xc[:, a].T @ (w[:, None] * Xc[:, b]))
    near(D[:50][:, a].crossprod(), X[:50, a].T @ X[:50, a])
    Dd = XtX.design_matrix(np.asfortranarray(X.copy()))
    near(Dd[:, a].crossprod(Dd[:, b]), X[:, a].T @ X[:, b])
    near(_gram_sel(Dd, a, None, b), X[:, a].T @ X[:, b])
    # all the columns on one side (D[:, j] of all of them in order is D itself): not the symmetric product
    near(Dd[:, a].crossprod(Dd), X[:, a].T @ X)
    near(Dd[:, a].crossprod(Dd[:, np.arange(X.shape[1])], weights=w), X[:, a].T @ (w[:, None] * X))
    near(Dd.crossprod(Dd[:, b]), X.T @ X[:, b])


def test_wide_design_block():
    rng = np.random.default_rng(7)
    m, L = 3000, 2500
    d = pd.DataFrame({"x": rng.normal(size=m), "f": pd.Categorical(rng.integers(0, L, m), categories=range(L)),
                      "h": rng.integers(0, 5, m).astype(str)})
    W = XtX.design_matrix("~ x + h + f", d)
    assert _sel_pays(W, None, 8, 8, None)
    assert not _sel_pays(W, None, W.p, W.p, None)
    K = np.array([0, 1, 2, W.p - 1, 100, 1, 1500])
    XK = np.asarray(W[:, K])
    near(W[:, K].crossprod(), XK.T @ XK)
    near(W[:, K].crossprod(W[:, [6, 1]]), XK.T @ np.asarray(W[:, [6, 1]]))
    ww = rng.uniform(size=m)
    near(W[:, K].crossprod(weights=ww), XK.T @ (ww[:, None] * XK))


def test_blocks_nonfinite(case):
    d, D, X, w = case
    dn = d.copy()
    dn.loc[[4, 9], "x"] = [np.inf, -np.inf]
    dn.loc[11, "z"] = np.inf
    Dn = XtX.design_matrix("~ x * f + np.log(z) + h", dn, na_action="ignore")
    Xn = np.asarray(Dn)
    p = Xn.shape[1]
    for a in ([0, 2], [1, 2, 1], [p - 1, 0], list(range(p)), [Dn.columns.index("np.log(z)")]):
        for b in ([0, 3], [p - 1], [1, 1]):
            a_, b_ = np.array(a), np.array(b)
            same_na(Dn[:, a_].crossprod(), mm(Xn[:, a_].T, Xn[:, a_]))
            same_na(Dn[:, a_].crossprod(Dn[:, b_]), mm(Xn[:, a_].T, Xn[:, b_]))
            same_na(_gram_sel(Dn, a_), mm(Xn[:, a_].T, Xn[:, a_]))
            same_na(_gram_sel(Dn, a_, None, b_), mm(Xn[:, a_].T, Xn[:, b_]))
    assert np.all(np.isfinite(Dn[:, [0, 4]].crossprod()))  # (x left out)
    wn = w.copy()
    wn[3] = np.nan
    same_na(_gram_sel(Dn * wn, np.array([0, 2])), mm(Xn[:, [0, 2]].T, wn[:, None] ** 2 * Xn[:, [0, 2]]))
    same_na(_gram_sel(Dn, np.array([0, 4]), Dn * wn, np.array([0, 3])),
            mm(Xn[:, [0, 4]].T, wn[:, None] * Xn[:, [0, 3]]))


def test_threads_same_values():
    rng = np.random.default_rng(3)
    m = 40000
    d = pd.DataFrame({"x": rng.normal(size=m), "f": rng.integers(0, 300, m).astype(str)})
    D = XtX.design_matrix("~ x + f", d)
    K = np.array([0, 1, 50, 1])
    old = XtX.threads()
    try:
        XtX.threads(1)
        a = _gram_sel(D, K)
        XtX.threads(4)
        near(_gram_sel(D, K), a, 1e-12)
    finally:
        XtX.threads(old)


# ---------------------------------------------------------------------------
# B. Cross-Grams of two designs on the same rows
# ---------------------------------------------------------------------------

def test_cross_gram(case):
    d, D, X, w = case
    p = X.shape[1]
    a = cols(p, I)
    Z = XtX.design_matrix("~ np.square(x) + h:z + k", d)
    Zm = np.asarray(Z)
    near(D.crossprod(Z), X.T @ Zm)
    near(D.T @ Z, X.T @ Zm)
    near(D.crossprod(Z, weights=w), X.T @ (w[:, None] * Zm))
    near((D * w).crossprod(Z), X.T @ (w[:, None] * Zm))
    near(D[:, a].crossprod(Z), X[:, a].T @ Zm)
    near(D[:, a].T @ Z[:, [2, 0, 2]], X[:, a].T @ Zm[:, [2, 0, 2]])
    Jc = D.with_data(d.assign(x=d.x + 1)) - D
    Xc = np.asarray(D.with_data(d.assign(x=d.x + 1))) - X
    near(Jc.crossprod(Z), Xc.T @ Zm)
    near(Jc.T @ Z, Xc.T @ Zm)
    near(Z.crossprod(Jc, weights=w), Zm.T @ (w[:, None] * Xc))
    with pytest.raises(ValueError, match="same rows"):
        D.crossprod(XtX.design_matrix("~ x", d.iloc[:10]))
    with pytest.raises(TypeError, match="design in memory"):
        D.crossprod(np.ones((len(d), 2)))


def test_remote_errors():
    duckdb = pytest.importorskip("duckdb")
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"y": rng.normal(size=50), "x": rng.normal(size=50), "z": rng.normal(size=50),
                      "g": rng.choice(list("ab"), 50)})
    con = duckdb.connect()
    con.register("d", d)
    R = XtX.design_matrix("y ~ x", con, table="d")
    R2 = XtX.design_matrix("y ~ z", con, table="d")
    with pytest.raises(NotImplementedError, match="two remote designs"):
        R.crossprod(R2)
    near(R.crossprod(R), R.crossprod())
    D = XtX.design_matrix("y ~ x", d)
    with pytest.raises(TypeError, match="remote"):
        D.crossprod(R)
    con.close()
