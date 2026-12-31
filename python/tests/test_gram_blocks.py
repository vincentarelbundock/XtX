"""Gram blocks without the full Gram (xtx#3d4a), cross-Grams of two designs on the same rows, and Gram matrices per
group in one pass (xtx#qxxc), against dense references (as r/inst/tinytest/test_gram_blocks.R)."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX import quadratic_diagonal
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


def blocks(A, B, g, w=None, levels=None):
    lv = np.unique(g) if levels is None else levels
    w = np.ones(len(g)) if w is None else w
    return np.stack([mm(A[g == k].T, B[g == k] * w[g == k, None]) for k in lv])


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
    D = design_matrix("~ x * f + np.log(z) + h", d, ensure_full_rank=True)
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
    near(D[:, a].T @ (w[:, None] * D[:, b]), X[:, a].T @ (w[:, None] * X[:, b]))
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
    Jc = design_matrix(D, d.assign(x=d.x + 1)) - D
    Xc = np.asarray(design_matrix(D, d.assign(x=d.x + 1))) - X
    near(Jc[:, a].crossprod(Jc[:, b]), Xc[:, a].T @ Xc[:, b])
    near((2 * Jc)[:, a].T @ (w[:, None] * Jc[:, b]), 2 * Xc[:, a].T @ (w[:, None] * Xc[:, b]))
    near(D[:50][:, a].crossprod(), X[:50, a].T @ X[:50, a])
    Dd = XtX.from_array(np.asfortranarray(X.copy()))
    near(Dd[:, a].crossprod(Dd[:, b]), X[:, a].T @ X[:, b])
    near(_gram_sel(Dd, a, None, b), X[:, a].T @ X[:, b])
    # all the columns on one side (D[:, j] of all of them in order is D itself): not the symmetric product
    near(Dd[:, a].crossprod(Dd), X[:, a].T @ X)
    near(Dd[:, a].T @ (w[:, None] * Dd[:, np.arange(X.shape[1])]), X[:, a].T @ (w[:, None] * X))
    near(Dd.crossprod(Dd[:, b]), X.T @ X[:, b])


@pytest.mark.parametrize("p", [63, 128])
def test_narrow_request_in_tall_design(p):
    data = pd.DataFrame(np.random.default_rng(1).normal(size=(4096, p - 1)),
                        columns=[f"x{i}" for i in range(p - 1)])
    d = design_matrix("1+" + "+".join(data.columns), data)
    assert _sel_pays(d, 2, 2, None)
    a = np.asarray(d)[:, [0, p - 1]]
    near(d[:, [0, p - 1]].crossprod(), a.T @ a)


def test_wide_design_block():
    rng = np.random.default_rng(7)
    m, L = 3000, 2500
    d = pd.DataFrame({"x": rng.normal(size=m), "f": pd.Categorical(rng.integers(0, L, m), categories=range(L)),
                      "h": rng.integers(0, 5, m).astype(str)})
    W = design_matrix("~ x + h + f", d)
    assert _sel_pays(W, 8, 8, None)
    assert not _sel_pays(W, W.p, W.p, None)
    K = np.array([0, 1, 2, W.p - 1, 100, 1, 1500])
    XK = np.asarray(W[:, K])
    near(W[:, K].crossprod(), XK.T @ XK)
    near(W[:, K].crossprod(W[:, [6, 1]]), XK.T @ np.asarray(W[:, [6, 1]]))
    ww = rng.uniform(size=m)
    near(W[:, K].T @ (ww[:, None] * W[:, K]), XK.T @ (ww[:, None] * XK))


def test_blocks_nonfinite(case):
    d, D, X, w = case
    dn = d.copy()
    dn.loc[[4, 9], "x"] = [np.inf, -np.inf]
    dn.loc[11, "z"] = np.inf
    Dn = design_matrix("~ x * f + np.log(z) + h", dn, na_action="ignore")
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
    # scheduling scale lowered to 64 rows (8192 by default); the structured kernels' blocks of 2048 rows: 4 blocks
    from XtX import _core

    rng = np.random.default_rng(3)
    m = 6500
    d = pd.DataFrame({"x": rng.normal(size=m), "f": rng.integers(0, 300, m).astype(str)})
    D = design_matrix("~ x + f", d)
    K = np.array([0, 1, 50, 1])
    old = XtX.options()["threads"]
    old_chunk = _core.min_chunk_rows(64)
    try:
        XtX.options(threads=1)
        a, b = _gram_sel(D, K), D.crossprod(by=d.f)
        XtX.options(threads=4)
        near(_gram_sel(D, K), a, 1e-12)
        near(D.crossprod(by=d.f), b, 1e-12)
    finally:
        XtX.options(threads=old)
        _core.min_chunk_rows(old_chunk)


# ---------------------------------------------------------------------------
# B. Cross-Grams of two designs on the same rows
# ---------------------------------------------------------------------------

def test_cross_gram(case):
    d, D, X, w = case
    p = X.shape[1]
    a = cols(p, I)
    Z = design_matrix("~ np.square(x) + h:z + k", d)
    Zm = np.asarray(Z)
    near(D.crossprod(Z), X.T @ Zm)
    near(D.T @ Z, X.T @ Zm)
    near(D.T @ (w[:, None] * Z), X.T @ (w[:, None] * Zm))
    near((D * w).crossprod(Z), X.T @ (w[:, None] * Zm))
    near(D[:, a].crossprod(Z), X[:, a].T @ Zm)
    near(D[:, a].T @ Z[:, [2, 0, 2]], X[:, a].T @ Zm[:, [2, 0, 2]])
    Jc = design_matrix(D, d.assign(x=d.x + 1)) - D
    Xc = np.asarray(design_matrix(D, d.assign(x=d.x + 1))) - X
    near(Jc.crossprod(Z), Xc.T @ Zm)
    near(Jc.T @ Z, Xc.T @ Zm)
    near(Z.T @ (w[:, None] * Jc), Zm.T @ (w[:, None] * Xc))
    with pytest.raises(ValueError, match="same rows"):
        D.crossprod(design_matrix("~ x", d.iloc[:10]))
    with pytest.raises(TypeError, match="design in memory"):
        D.crossprod(np.ones((len(d), 2)))


# ---------------------------------------------------------------------------
# C. Gram matrices per group
# ---------------------------------------------------------------------------

def test_groups(case):
    d, D, X, w = case
    p = X.shape[1]
    g = XtX.design_groups(D, d[["g"]])
    G = D.crossprod(by=g)
    assert G.shape == (4, p, p)
    assert list(g.levels["g"]) == ["s", "u", "v", "w"]
    gv = d.g.to_numpy()
    near(G, blocks(X, X, gv))
    near(G.sum(0), X.T @ X)  # the sum over the groups is the Gram matrix
    Gw = D.crossprod(w[:, None] * D, by=g)
    near(Gw, blocks(X, X, gv, w))
    near(Gw.sum(0), X.T @ (w[:, None] * X))
    near(D.crossprod(by=d.k), blocks(X, X, d.k.to_numpy()))
    a, b = cols(p, I), cols(p, J)
    Z = design_matrix("~ np.square(x) + h:z + k", d)
    near(D[:, a].crossprod(Z, by=d.g), blocks(X[:, a], np.asarray(Z), gv))
    Jc = design_matrix(D, d.assign(x=d.x + 1)) - D
    Xc = np.asarray(design_matrix(D, d.assign(x=d.x + 1))) - X
    near(Jc[:, a].crossprod(w[:, None] * Jc[:, b], by=g), blocks(Xc[:, a], Xc[:, b], gv, w))
    Dd = XtX.from_array(np.asfortranarray(X.copy()))
    near(Dd.crossprod(by=g), blocks(X, X, gv))
    # the global column space: a group without a level has zeros there
    G1 = G[0]  # "s"
    for lv in set("bcdef") - set(d.f[d.g == "s"]):
        j = D.columns.index(f"f[T.{lv}]")
        assert np.all(G1[j] == 0)
    assert np.all(G[:, D.columns.index("f[T.g]")] == 0)  # (the unused level)
    # leave one group out by subtraction: the Gram matrix of the other rows
    tot = X.T @ (w[:, None] * X)
    for k, lab in enumerate(g.levels["g"]):
        r = gv != lab
        near(tot - Gw[k], X[r].T @ (w[r, None] * X[r]), 1e-9)


def test_groups_shapes_and_batches(case):
    d, D, X, w = case
    n, p = X.shape
    g = XtX.design_groups(D, d[["g"]])
    G = D.crossprod(by=g)
    near(D.crossprod(by=np.ones(n))[0], X.T @ X)
    Gr = D[:, [0, 1]].crossprod(by=np.arange(n))
    assert Gr.shape == (n, 2, 2)
    near(Gr[17], np.outer(X[17, :2], X[17, :2]))
    gs = np.where(np.arange(n) % 97 == 0, n - np.arange(n), 0)
    near(D.crossprod(by=gs), blocks(X, X, gs))
    near(D.crossprod(by=g, groups=[2, 0]), G[[2, 0]])
    tot = D.crossprod(by=g, groups=[0, 1]).sum(0) + D.crossprod(by=g, groups=np.array([2, 3])).sum(0)
    near(tot, X.T @ X)
    with pytest.raises(ValueError, match=r"4 x 17 x 17"):
        D.crossprod(by=g, max_size=100)
    assert D.crossprod(by=g, groups=[1], max_size=300).shape == (1, p, p)
    with pytest.raises(IndexError):
        D.crossprod(by=g, groups=[4])
    with pytest.raises(ValueError, match="twice"):
        D.crossprod(by=g, groups=[1, 1])
    with pytest.raises(TypeError):
        D.crossprod(by=g, groups=[0.5])
    with pytest.raises(ValueError, match="one value per row"):
        D.crossprod(by=d.g.to_numpy()[1:])
    with pytest.raises(ValueError, match="missing"):
        D.crossprod(by=np.where(np.arange(n) == 3, None, d.g.to_numpy()))
    with pytest.raises(ValueError, match="with `by`"):
        D.crossprod(groups=[1])
    with pytest.raises(ValueError, match="groups 10 rows"):
        D.crossprod(by=XtX.design_groups(D[:10], d[["g"]].iloc[:10]))


def test_groups_few_large():
    """Few large groups: the structured product of each group's rows (the same values as the row kernels)."""
    from XtX._algebra import _gram_groups_loop

    rng = np.random.default_rng(11)
    m = 9000
    d = pd.DataFrame({"x": rng.normal(size=m), "f": rng.integers(0, 5, m).astype(str), "g": rng.integers(1, 4, m)})
    D = design_matrix("~ x * f", d)
    X = np.asarray(D)
    w = rng.uniform(size=m)
    g = d.g.to_numpy()
    assert _gram_groups_loop(D, None, None, None, None, g.astype(np.int32), 3) is not None
    near(D.crossprod(by=g), blocks(X, X, g))
    near(D.crossprod(w[:, None] * D, by=g), blocks(X, X, g, w))
    near(D[:, [3, 1, 3]].crossprod(w[:, None] * D[:, [0, 2]], by=g), blocks(X[:, [3, 1, 3]], X[:, [0, 2]], g, w))
    near(D[:, [3, 1]].crossprod(D, by=g, groups=[2, 0]), blocks(X[:, [3, 1]], X, g, levels=[3, 1]))
    near(D.crossprod(by=g), _gram_sel(D, None, codes=g, G=3))


def test_group_partition_order():
    # Exactly one block per group on average, including an
    # empty middle group. Preserve source order within each segment.
    from XtX import _core

    codes = np.tile(np.array([3, 1, 0], dtype=np.int32), 3072)
    order, cuts = _core.gram_partition(2, 2, 2, codes, 3, None)
    np.testing.assert_array_equal(cuts, [0, 3072, 3072, 6144])
    np.testing.assert_array_equal(order, np.r_[1:9216:3, 0:9216:3])
    codes[0] = 0
    assert _core.gram_partition(2, 2, 2, codes, 3, None) is None


def test_groups_narrow_block_and_small_batch():
    from XtX._algebra import _gram_groups_loop

    codes = np.ones(2048, dtype=np.int32)
    D = design_matrix("~ 0 + f", pd.DataFrame({"f": np.tile(np.arange(512).astype(str), 4)}))
    j = np.array([0])
    assert _gram_groups_loop(D, None, j, j, None, codes, 1) is None
    near(D[:, 0].crossprod(by=codes, max_size=1), [[[4.0]]])

    codes[1:] = 0
    assert _gram_groups_loop(D, None, None, None, None, codes, 1) is None


def test_remote_errors():
    duckdb = pytest.importorskip("duckdb")
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"y": rng.normal(size=50), "x": rng.normal(size=50), "z": rng.normal(size=50),
                      "g": rng.choice(list("ab"), 50)})
    con = duckdb.connect()
    con.register("d", d)
    R = design_matrix("y ~ x", con, table="d")
    R2 = design_matrix("y ~ z", con, table="d")
    with pytest.raises(NotImplementedError, match="per group"):
        R.crossprod(by=XtX.design_groups(R, "g"))
    with pytest.raises(NotImplementedError, match="two remote designs"):
        R.crossprod(R2)
    near(R.crossprod(R), R.crossprod())
    D = design_matrix("y ~ x", d)
    with pytest.raises(TypeError, match="remote"):
        D.crossprod(R)
    con.close()


def test_memory_planning():
    from XtX import _core, _ops

    assert _core.block_rows(0) == 2**20
    assert _core.block_rows(3, True) == (2**18) // 3
    assert _core.block_rows(2**21) == 1
    assert _core.block_rows(2**21, True) == 1
    assert _core.group_size(2**20, 2**20, 2**20) == 2**60
    assert _core.GROUP_MAX == 1e8
    D = XtX.from_array(np.ones((5, 2)))
    assert [len(x) for _, _, x in _ops.dense_chunks(D, chunk=2)] == [2, 2, 1]


def test_direct_numeric_selection():
    rng = np.random.default_rng(137)
    data = pd.DataFrame(rng.normal(size=(131, 80)), columns=[f"x{i}" for i in range(80)])
    d = design_matrix("1+" + "+".join(data.columns), data)
    x = np.asarray(d)
    w = rng.normal(size=len(data))
    g = np.arange(len(data)) % 3
    for cols in ([80, 0, 2], [2, 0, 2]):
        b, z = d[:, cols], x[:, cols]
        v = rng.normal(size=(3, 3))
        near(quadratic_diagonal(b, v), ((z @ v) * z).sum(1))
        near(b.crossprod(), z.T @ z)
        near(b.T @ (w[:, None] * b), z.T @ (z * w[:, None]))
        near(b.crossprod(w[:, None] * b, by=g, groups=[2, 0]),
             np.stack([z[g == i].T @ (z[g == i] * w[g == i, None]) for i in (2, 0)]))


@pytest.mark.parametrize("formula", ["~ x * z", "~ 0 + x + z", "~ x * z + u + v",
                                     "~ x * z * u", "~ x * z * u + v"])
def test_numeric_gram_without_scan(formula):
    d = pd.DataFrame(np.random.default_rng(7).normal(size=(4099, 4)), columns=list("xzuv"))
    D = design_matrix(formula, d)
    G = D.crossprod()
    assert "struct_ok" not in D._cache
    X = np.asarray(D)
    near(G, X.T @ X)
    np.testing.assert_array_equal(G, G.T)
    d.loc[4098, ["x", "z"]] = [np.inf, 0.0]
    D = design_matrix(formula, d, na_action="ignore")
    X = np.asarray(D)
    same_na(D.crossprod(), mm(X.T, X))
    assert not D.structured
