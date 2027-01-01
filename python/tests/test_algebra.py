"""Combinations of designs (D1 - D0, s1 * D1 - s0 * D0) and column subsets
(D[:, j]), against explicitly constructed dense matrices."""

import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import quadratic_diagonal
from _frames import design_matrix, to_polars


def same(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def close(a, b, rtol=1e-12, atol=1e-12):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=atol)


@pytest.fixture
def setup():
    rng = np.random.default_rng(42)
    n = 60
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n),
                      "f": rng.choice(list("abc"), n), "g": rng.choice(list("uv"), n)})
    D = design_matrix("~ x * f + z:g + f:g", d)
    D1 = design_matrix(D, d.assign(x=d.x + 1))
    D0 = design_matrix(D, d.assign(f="a"))
    return rng, d, D, D1, D0


def test_combination_products(setup):
    rng, d, D, D1, D0 = setup
    n, p = D.shape
    J = D1 - D0
    assert isinstance(J, XtX.DesignCombination)
    assert J.shape == (n, p) and len(J) == n and J.columns == D.columns
    X = np.asarray(D1) - np.asarray(D0)
    same(np.asarray(J), X)
    b, B = rng.normal(size=p), rng.normal(size=(p, 3))
    y, Y = rng.normal(size=n), rng.normal(size=(n, 2))
    w = rng.uniform(size=n)
    close(J @ b, X @ b)
    close(J @ B, X @ B)
    close(J.T @ y, X.T @ y)
    close(J.T @ Y, X.T @ Y)
    close(Y.T @ J, Y.T @ X)
    close(y @ J, y @ X)
    close(J.T.T @ b, X @ b)
    close(J.sum(), X.sum(0))
    close(J.sum(axis=1), X.sum(1))
    close(J.sum(weights=w), w @ X)
    close(J.mean(), X.mean(0))
    close(J.mean(axis=1), X.mean(1))
    close(J.mean(weights=w), w @ X / w.sum())
    with pytest.raises(ValueError):
        J.sum(axis=1, weights=w)
    with pytest.raises(ValueError):
        J @ np.ones(p + 1)
    # the Gram matrix has the cross products of the two designs
    G = X.T @ X
    close(J.crossprod(), G)
    close(J.T @ J, G)
    close(J.crossprod(weights=w), X.T @ (w[:, None] * X))
    X1, X0 = np.asarray(D1), np.asarray(D0)
    assert not np.allclose(G, X1.T @ X1 - X0.T @ X0)


def test_quadratic_diagonal_cross_terms(setup):
    rng, d, D, D1, D0 = setup
    p = D.p
    J = D1 - D0
    X1, X0 = np.asarray(D1), np.asarray(D0)
    X = X1 - X0
    A = rng.normal(size=(p, p))
    for V in (A @ A.T, A):  # symmetric, and not symmetric
        q = quadratic_diagonal(J, V)
        close(q, np.sum((X @ V) * X, axis=1), rtol=1e-10, atol=1e-10)
        diff = np.sum((X1 @ V) * X1, axis=1) - np.sum((X0 @ V) * X0, axis=1)
        assert not np.allclose(q, diff)
    with pytest.raises(ValueError, match="finite"):
        quadratic_diagonal(J, np.full((p, p), np.nan))
    with pytest.raises(ValueError):
        quadratic_diagonal(J, np.eye(p + 1))


def test_scaled_combinations(setup):
    rng, d, D, D1, D0 = setup
    n, p = D.shape
    X1, X0 = np.asarray(D1), np.asarray(D0)
    s1, s0 = rng.normal(size=n), rng.normal(size=n)
    s1[:5] = 0.0
    s0[5:10] = 0.0
    s0[10:15] = -2.0
    b = rng.normal(size=p)
    V = np.cov(rng.normal(size=(p, 3 * p)))
    cases = [
        (s1 * D1 - s0 * D0, s1[:, None] * X1 - s0[:, None] * X0),
        (D1 * s1 + D0, s1[:, None] * X1 + X0),
        (2 * (D1 - D0), 2 * (X1 - X0)),
        ((D1 - D0) / 4, (X1 - X0) / 4),
        (-(D1 - D0), X0 - X1),
        (+(D1 - D0), X1 - X0),
        (D1 - 0.5 * D0, X1 - 0.5 * X0),
        (s1 * (D1 + D0), s1[:, None] * (X1 + X0)),
        (0 * D1 - D0, -X0),
    ]
    for J, X in cases:
        assert isinstance(J, XtX.DesignCombination)
        close(np.asarray(J), X)
        close(J @ b, X @ b)
        close(J.T @ s0, X.T @ s0)
        close(J.crossprod(), X.T @ X)
        close(quadratic_diagonal(J, V), np.sum((X @ V) * X, axis=1), rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError, match="scaled"):
        (D1 - D0) * np.ones(n + 1)


def test_cancellation():
    # identical entries cancel before any product: exact zeros, and no loss
    # of the small difference against a large level
    d = pd.DataFrame({"x": np.linspace(1e8, 1e8 + 10, 11), "f": list("abcabcabcab")})
    D = design_matrix("~ x * f", d)
    Z = D - D
    b = np.array([1.0, 1e3, -2.0, 3.0, 5.0, 7.0])
    assert np.all(Z @ b == 0) and np.all(quadratic_diagonal(Z, np.eye(6)) == 0)
    assert np.all(Z.crossprod() == 0)
    D1 = design_matrix(D, d.assign(x=d.x + 1e-3))
    J = D1 - D
    X = np.asarray(D1) - np.asarray(D)
    close(J @ b, X @ b, rtol=1e-15, atol=0)
    close(quadratic_diagonal(J, np.eye(6)), np.sum(X * X, axis=1), rtol=1e-15, atol=0)


def test_rows_of_combinations(setup):
    rng, d, D, D1, D0 = setup
    n, p = D.shape
    s = rng.normal(size=n)
    J = s * D1 - D0
    X = np.asarray(J)
    b = rng.normal(size=p)
    V = np.eye(p) + 0.1
    mask = rng.uniform(size=n) < 0.5
    for i in (slice(3, 10), [0, 0, 5, 5, 5], np.array([-1, 2]), mask, 4, slice(None, None, -3)):
        Ji = J[i]
        ref = X[[i]] if isinstance(i, int) else X[i]
        assert isinstance(Ji, XtX.DesignCombination)
        same(np.asarray(Ji), ref)
        close(Ji @ b, ref @ b)
        close(quadratic_diagonal(Ji, V), np.sum((ref @ V) * ref, axis=1))
    same(np.asarray(J[...]), X)
    # repeated rows: each contributes
    Jr = J[[1, 1, 1, 2]]
    ref = X[[1, 1, 1, 2]]
    close(Jr.crossprod(), ref.T @ ref)
    close(Jr.sum(), ref.sum(0))


def test_statistic_and_finite(setup):
    rng, d, D, D1, D0 = setup
    J = D1 - D0
    X = np.asarray(J)
    w = rng.uniform(size=D.n)
    s = XtX.design_statistic(J, "mean", by=d.g, weights=w)
    for lv in ("u", "v"):
        m = (d.g == lv).to_numpy()
        close(s.values[list(s.index).index(lv)], w[m] @ X[m] / w[m].sum())
    close(XtX.design_statistic(J), X.sum(0))
    g = XtX.design_groups(D, d.g)
    close(g.T @ J, XtX.design_statistic(J, by=d.g).to_numpy())
    assert XtX.design_finite(J)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_nonfinite_inputs():
    d = pd.DataFrame({"x": [1.0, np.inf, 3.0, -np.inf, 5.0, 2.0], "f": list("ababab")})
    D = design_matrix("~ x * f", d)
    D1 = design_matrix(D, d.assign(x=d.x * 2))
    assert not D1.structured
    for J, X in [(D1 - D, np.asarray(D1) - np.asarray(D)),
                 (np.array([1.0, 0.0, 1.0, 1.0, np.nan, 1.0]) * D1 - D,
                  np.array([1.0, 0.0, 1.0, 1.0, np.nan, 1.0])[:, None] * np.asarray(D1) - np.asarray(D))]:
        same(np.asarray(J), X)
        b = np.array([1.0, 2.0, 0.0, 1.0])
        same(J @ b, X @ b)
        same(J.T @ np.ones(6), X.T @ np.ones(6))
        same(quadratic_diagonal(J, np.eye(4)), np.sum(X * X, axis=1))
        assert not XtX.design_finite(J)


def test_dense_designs():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(20, 4)), rng.normal(size=(20, 4))
    J = XtX.from_array(A) - 3 * XtX.from_array(B)
    X = A - 3 * B
    same(np.asarray(J), X)
    close(J @ np.ones(4), X.sum(1))
    V = rng.normal(size=(4, 4))
    close(quadratic_diagonal(J, V), np.sum((X @ V) * X, axis=1))
    close(J.crossprod(weights=np.arange(20.0)), X.T @ (np.arange(20.0)[:, None] * X))


def test_validation(setup):
    rng, d, D, D1, D0 = setup
    with pytest.raises(TypeError, match="two designs"):
        D1 + 1
    with pytest.raises(TypeError):
        1 - D1
    with pytest.raises(TypeError):
        np.ones(D.n) + D1
    with pytest.raises(ValueError, match="at most two"):
        D1 - D0 + D
    with pytest.raises(ValueError, match="at most two"):
        (D1 - D0) - (D1 - D0)
    with pytest.raises(ValueError, match="same columns"):
        D1 - design_matrix("~ x + f", d)
    # same columns, another model spec (a transform trained on other data)
    with pytest.raises(ValueError, match="model spec"):
        design_matrix("~ poly(x, 2)", d) - design_matrix("~ poly(x, 2)", d.assign(x=d.x * 2))
    with pytest.raises(ValueError, match="model spec"):
        design_matrix("~ center(x)", d) - design_matrix("~ center(x)", d.assign(x=d.x + 1))
    # renamed columns
    A = np.ones((5, 2))
    with pytest.raises(ValueError, match="same columns"):
        XtX.from_array(pd.DataFrame(A, columns=["a", "b"])) - XtX.from_array(pd.DataFrame(A, columns=["a", "c"]))
    with pytest.raises(ValueError, match="same rows"):
        D1 - D0[:10]
    # rows selected differently
    with pytest.raises(ValueError, match="same rows"):
        D1[:10] - D0[1:11]
    with pytest.raises(ValueError, match="same rows"):
        D - D[::-1]
    J = D1[:10] - D0[:10]
    close(np.asarray(J), np.asarray(D1)[:10] - np.asarray(D0)[:10])
    with pytest.raises(ValueError, match="two designs"):
        D1 * D0
    with pytest.raises(ValueError, match="two designs"):
        (D1 - D0) * D0


def test_row_correspondence():
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0], "f": list("abcab")})
    D = design_matrix("~ x + f", d)
    # equal n, but missing values dropped different rows
    a = d.assign(x=[np.nan, 2.0, 3.0, 4.0, 5.0])
    b = d.assign(x=[1.0, 2.0, 3.0, 4.0, np.nan])
    Da, Db = design_matrix(D, a), design_matrix(D, b)
    assert Da.n == Db.n == 4
    with pytest.raises(ValueError, match="not the same rows"):
        Da - Db
    # the same rows dropped: fine
    c = b.assign(x=b.x * 2)
    same(np.asarray(design_matrix(D, c) - Db), np.asarray(design_matrix(D, c)) - np.asarray(Db))
    # the same positions under different indexes
    with pytest.raises(ValueError, match="row indexes"):
        design_matrix(D, d.set_axis([5, 6, 7, 8, 9])) - D
    # duplicate labels: matched by the positions of the rows
    dup = d.set_axis([0, 0, 1, 1, 2])
    D1, D0 = design_matrix(D, dup.assign(x=dup.x + 1)), design_matrix(D, dup)
    close(np.asarray(D1 - D0), np.asarray(D1) - np.asarray(D0))
    # ... and refused when the positions are unknown
    left = XtX.from_array(dup[["x"]])
    right = XtX.from_array(dup.assign(x=dup.x + 1)[["x"]])
    with pytest.raises(ValueError, match="duplicate"):
        left - right
    # polars data have no index: the positions are checked
    pl = pytest.importorskip("polars")
    P = design_matrix("~ x + f", to_polars(d))
    Pa, Pb = design_matrix(P, to_polars(a)), design_matrix(P, to_polars(b))
    with pytest.raises(ValueError, match="not the same rows"):
        Pa - Pb


def test_remote_rejected():
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "f": list("abc")})
    con.execute("CREATE TABLE d AS SELECT * FROM d")
    R = design_matrix("~ x + f", con, table="d")
    L = design_matrix("~ x + f", d)
    with pytest.raises(TypeError, match="remote"):
        L - R


# ----------------------------------------------------------------------
# Column subsets
# ----------------------------------------------------------------------


def test_column_indices(setup):
    rng, d, D, D1, D0 = setup
    X = np.asarray(D)
    p = D.p
    mask = np.zeros(p, dtype=bool)
    mask[[1, 4, 5]] = True
    cases = [
        (2, [2]), (-1, [p - 1]), ("x", [1]), ([3, 1], [3, 1]), (["z:g[u]", "x"], [D.columns.index("z:g[u]"), 1]),
        (slice(1, 4), [1, 2, 3]), (slice(None, None, -2), list(range(p))[::-1][::2]), (mask, [1, 4, 5]),
        (np.array([0, 0, 2]), [0, 0, 2]), (pd.Index(["x", "x"]), [1, 1]), ([], []), (np.int64(3), [3]),
    ]
    for j, ref in cases:
        S = D[:, j]
        assert isinstance(S, XtX.DesignColumns), j
        assert S.shape == (D.n, len(ref)) and S.columns == [D.columns[k] for k in ref]
        same(np.asarray(S), X[:, ref])
    assert D[:, list(range(p))] is D.__wrapped__
    assert isinstance(D[:, :], XtX.Design)  # rows, as before
    same(np.asarray(D[2:5, :]), X[2:5])
    with pytest.raises(KeyError):
        D[:, "nope"]
    with pytest.raises(IndexError):
        D[:, p]
    with pytest.raises(IndexError):
        D[:, mask[:-1]]
    with pytest.raises(IndexError, match="two arrays"):
        D[[0, 1], [0, 1]]
    with pytest.raises(IndexError, match="two arrays"):
        D[np.ones(D.n, bool), [0]]
    with pytest.raises(IndexError):
        D[:, 1.5]
    with pytest.raises(TypeError):
        D[0, 1, 2]
    dup = XtX.from_array(pd.DataFrame(np.ones((3, 2)), columns=["a", "a"]))
    with pytest.raises(ValueError, match="Several"):
        dup[:, "a"]
    same(np.asarray(dup[:, [1, 0]]), np.ones((3, 2)))
    # rows and columns
    same(np.asarray(D[3, [0, 2]]), X[[3]][:, [0, 2]])
    same(np.asarray(D[[3, 1], 2]), X[[3, 1]][:, [2]])
    same(np.asarray(D[2:9:2, ::-1]), X[2:9:2, ::-1])
    same(np.asarray(D[..., "x"]), X[:, [1]])
    # nested
    S = D[5:][:, [4, 1, 2]][[0, 3, 3]][:, [2, 0]]
    same(np.asarray(S), X[5:][:, [4, 1, 2]][[0, 3, 3]][:, [2, 0]])
    assert S._parent.p == p  # a subset of a subset is a subset of the parent


def test_column_products(setup):
    rng, d, D, D1, D0 = setup
    n = D.n
    J = 0.5 * D1 - D0
    w = rng.uniform(size=n)
    for parent in (D, -2.0 * D, J, XtX.from_array(np.asarray(D1))):
        P = np.asarray(parent)
        for k in ([1, 4], [4, 1, 1, 0], [], [2]):
            S = parent[:, k]
            X = P[:, k]
            b = rng.normal(size=len(k))
            B = rng.normal(size=(len(k), 2))
            close(S @ b, X @ b)
            close(S @ B, X @ B)
            close(S.T @ w, X.T @ w)
            close(w @ S, w @ X)
            close(S.crossprod(), X.T @ X)
            close(S.crossprod(weights=w), X.T @ (w[:, None] * X))
            close(S.sum(), X.sum(0))
            close(S.sum(axis=1), X.sum(1))
            close(S.mean(weights=w), w @ X / w.sum())
            close(S.mean(axis=1) if len(k) else np.zeros(n), X.mean(1) if len(k) else np.zeros(n))
            A = rng.normal(size=(len(k), len(k)))
            close(quadratic_diagonal(S, A), np.sum((X @ A) * X, axis=1), rtol=1e-10, atol=1e-10)
            if k:
                close(XtX.design_statistic(S, "sum", by=d.f).to_numpy(), np.vstack([X[(d.f == lv).to_numpy()].sum(0) for lv in "abc"]))


def test_combination_columns_and_covariance(setup):
    # the key example: (D1 - D0)[:, keep] with the matching block of V
    rng, d, D, D1, D0 = setup
    p = D.p
    keep = ["x", "x:f[T.b]", "x:f[T.c]"]
    k = [D.columns.index(c) for c in keep]
    A = rng.normal(size=(p, p))
    V = A @ A.T
    beta = rng.normal(size=p)
    S = (D1 - D0)[:, keep]
    X = (np.asarray(D1) - np.asarray(D0))[:, k]
    close(S @ beta[k], X @ beta[k])
    Vk = V[np.ix_(k, k)]
    close(quadratic_diagonal(S, Vk), np.sum((X @ Vk) * X, axis=1), rtol=1e-10, atol=1e-10)
    # subsets combine as the combination of their parents
    S2 = D1[:, keep] - D0[:, keep]
    assert isinstance(S2, XtX.DesignColumns)
    close(np.asarray(S2), X)
    close(np.asarray(2 * S), 2 * X)
    close(np.asarray(-S), -X)
    with pytest.raises(ValueError, match="subset alike"):
        D1[:, keep] - D0[:, keep[:2]]
    with pytest.raises(ValueError, match="subset alike"):
        D1[:, keep] - D0
    # rows of the subset
    same(np.asarray(S[[2, 2, 0]]), X[[2, 2, 0]])


def test_columns_nonfinite_elsewhere():
    # a column left out that is not finite does not leak 0 * Inf = NaN into the rows of the others
    d = pd.DataFrame({"x": [1.0, np.inf, 3.0, np.nan, 5.0], "z": [1.0, 2.0, 3.0, 4.0, 5.0], "f": list("ababa")})
    D = design_matrix("~ x + z + f", d, na_action="ignore")
    X = np.asarray(D)
    S = D[:, ["z", "f[T.b]"]]
    Xs = X[:, [2, 3]]
    same(S @ np.array([1.0, 2.0]), Xs @ np.array([1.0, 2.0]))
    same(quadratic_diagonal(S, np.eye(2)), np.sum(Xs * Xs, axis=1))
    same(S.sum(axis=1), Xs.sum(1))
    same(S.crossprod(), Xs.T @ Xs)
    assert XtX.design_finite(S) and not XtX.design_finite(D[:, ["x"]])
    J = design_matrix(D, d.assign(z=d.z * 3)) - D
    Xj = np.asarray(J)[:, [2]]
    same(J[:, "z"] @ np.array([2.0]), Xj @ np.array([2.0]))


def test_rank_deficient_columns():
    rng = np.random.default_rng(9)
    A = rng.normal(size=(30, 3))
    D = XtX.from_array(np.column_stack([A, A[:, 0] + A[:, 1]]))
    S = D[:, [3, 0, 1]]
    X = np.asarray(D)[:, [3, 0, 1]]
    close(S.crossprod(), X.T @ X)
    assert np.linalg.matrix_rank(S.crossprod()) == 2


# ----------------------------------------------------------------------
# Memory: no n x p matrix
# ----------------------------------------------------------------------


def test_memory_no_dense_matrix():
    rng = np.random.default_rng(0)
    n = 5000  # (each product's peak is a few vectors of n: the same fraction of the dense matrix at any n)
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n),
                      "f": rng.choice([f"l{k}" for k in range(20)], n)})
    D = design_matrix("~ x * f + z", d)
    p = D.p
    dense = n * p * 8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D1, D0 = design_matrix(D, d.assign(x=d.x + 1)), design_matrix(D, d.assign(f="l0"))
    J = D1 - D0
    beta = rng.normal(size=p)
    V = np.eye(p)
    keep = [k for k, c in enumerate(D.columns) if c.startswith("x")]
    tracemalloc.start()
    try:
        for f in (lambda: J @ beta, lambda: quadratic_diagonal(J, V), lambda: J.crossprod(),
                  lambda: J[:, keep] @ beta[keep],
                  lambda: quadratic_diagonal(J[:, keep], V[np.ix_(keep, keep)])):
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            f()
            assert tracemalloc.get_traced_memory()[1] - base < dense / 8
        # (the check sees numpy's allocations)
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        np.asarray(J)
        assert tracemalloc.get_traced_memory()[1] - base >= dense
    finally:
        tracemalloc.stop()


# ----------------------------------------------------------------------
# Review 1318
# ----------------------------------------------------------------------


def test_outer_scale_after_the_difference():
    # 3 * (D1 - D0) scales the joint row: 3 * ((2^52 + 1) - 2^52) = 3, where
    # 3 * (2^52 + 1) - 3 * 2^52 rounds to 4
    big = 2.0**52
    A = np.array([[big + 1, 1.0], [big, 2.0], [1.0, 3.0]])
    B = np.array([[big, 1.0], [big, 1.0], [0.5, 1.0]])
    J0 = XtX.from_array(A.copy()) - XtX.from_array(B.copy())
    s = np.array([3.0, -3.0, 0.5])
    X = s[:, None] * (A - B)
    assert X[0, 0] == 3.0
    for J in (3 * J0 * np.array([1.0, -1.0, 1 / 6]), J0 * s, s * J0, J0 / (1 / s)):
        same(np.asarray(J), X)
        same(J @ np.array([1.0, 0.0]), X[:, 0])
        same(J.T @ np.array([1.0, 0.0, 0.0]), X[0])
        same(J.sum(), X.sum(0))
        same(J.crossprod(), X.T @ X)
        same(J.crossprod(weights=np.array([2.0, 1.0, 1.0])), X.T @ (np.array([2.0, 1.0, 1.0])[:, None] * X))
        same(quadratic_diagonal(J, np.eye(2)), np.sum(X * X, axis=1))
        same(XtX.design_statistic(J, by=[0, 0, 1]).to_numpy(), np.vstack([X[:2].sum(0), X[2:]]))
        same(np.asarray(J[[0, 0]]), X[[0, 0]])
        same(J[:, [0]] @ np.array([1.0]), X[:, 0])
    # Even an infinite outer scale follows the difference. In the full
    # projection, 0 * Inf contributes NaN. Selecting column 1 excludes it.
    t = np.array([1e200, 1.0, np.inf])
    with np.errstate(invalid="ignore"):
        Jt = t * J0
        ref = t[:, None] * (A - B)
        same(np.asarray(Jt), ref)
        b = np.array([0.0, 1.0])
        same(Jt @ b, (ref * b).sum(axis=1))
        same(Jt[:, [1]] @ np.ones(1), ref[:, 1])
        separate = t * XtX.from_array(A.copy()) - t * XtX.from_array(B.copy())
        same(np.asarray(separate), t[:, None] * A - t[:, None] * B)
    # separately scaled operands are scaled before the difference
    K = 3 * XtX.from_array(A.copy()) - 3 * XtX.from_array(B.copy())
    assert np.asarray(K)[0, 0] == 4.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_columns_follow_shared_storage():
    # a design made from the caller's array reads it: the rows corrected for a
    # non-finite column left out are found again after the array changes
    X = np.asfortranarray(np.array([[1.0, np.inf], [2.0, 3.0], [4.0, 5.0]]))
    D = XtX.from_array(X)
    assert D._shared
    S = D[:, [0]]
    same(S @ np.array([1.0]), [1.0, 2.0, 4.0])
    X[0, 0] = 7.0
    X[1, 1] = np.inf
    same(S @ np.array([1.0]), [7.0, 2.0, 4.0])
    same(quadratic_diagonal(S, np.eye(1)), [49.0, 4.0, 16.0])
    J = XtX.from_array(X) - XtX.from_array(np.zeros((3, 2)))
    SJ = J[:, [0]]
    same(SJ @ np.array([1.0]), [7.0, 2.0, 4.0])
    X[2, 0] = -1.0
    same(SJ @ np.array([1.0]), [7.0, 2.0, -1.0])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_columns_nonfinite_rows_in_blocks():
    # every row has a non-finite column left out: the dense rows are read a
    # block at a time, not all at once
    n, P = 100_000, 100
    X = np.full((n, P), np.inf, order="F")
    X[:, 0] = np.arange(n, dtype=float)
    D = XtX.from_array(X)
    S = D[:, [0]]
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out = S @ np.array([2.0])
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    same(out, 2.0 * np.arange(n))
    assert peak < n * P * 8 / 8
    assert XtX.design_finite(S)


# ----------------------------------------------------------------------
# Review 1319
# ----------------------------------------------------------------------


def test_direct_construction_checked():
    from XtX import _core

    rng = np.random.default_rng(5)
    wide, narrow = XtX.from_array(rng.normal(size=(4, 5))), XtX.from_array(rng.normal(size=(4, 2)))
    with pytest.raises(ValueError):
        XtX.DesignCombination([(narrow, None), (wide, None)])
    with pytest.raises(ValueError):
        XtX.DesignCombination([(wide, None), (narrow, -1.0)])
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="same columns"):
        XtX.DesignCombination([(design_matrix("~ x", d), None), (design_matrix("~ log(x)", d), None)])
    with pytest.raises(TypeError):
        XtX.DesignCombination([(narrow, None), (np.ones((4, 2)), None)])
    J = XtX.DesignCombination([(2 * narrow, None), (narrow, -1.0)])
    close(np.asarray(J), np.asarray(narrow))
    # the binding refuses terms whose columns fall outside p, or that make another count of columns
    X2, X5 = np.asfortranarray(np.ones((4, 2))), np.asfortranarray(np.ones((4, 5)))
    D2 = _core.Design(4, 2, [(0, 2, [("n", 0, X2)])])
    for bad in ([(0, 5, [("n", 0, X5)])], [(1, 2, [("n", 0, X2)])], [(0, 2, [("n", 0, X5)])],
                [(-1, 2, [("n", 0, X2)])], [(2, 1, [])]):
        with pytest.raises(ValueError):
            _core.Design(4, 2, bad)
    for other in (_core.Design(3, 1, [(0, 1, [])]), _core.Design(4, 1, [(0, 1, [])])):
        with pytest.raises(ValueError, match="different sizes"):
            _core.rows(0, (D2, None, other, None, None), np.ones((2, 1)), None, 1, 1)
    same(_core.rows(0, (D2, None, D2, -np.ones(4), None), np.ones((2, 1)), None, 1, 1), np.zeros((4, 1)))


def test_outer_scale_overflow_and_finite():
    # Scale the difference before projecting. Summing first would overflow.
    big = np.array([[1e308, 1e308], [1.0, 2.0]])
    D1, D0 = XtX.from_array(big.copy()), XtX.from_array(np.zeros((2, 2)))
    J = 0.5 * (D1 - D0)
    X = 0.5 * big
    same(np.asarray(J), X)
    same(J @ np.array([1.0, 1.0]), [1e308, 1.5])
    assert XtX.design_finite(J)
    # An outer scale cannot undo overflow of the preceding addition.
    with np.errstate(over="ignore"):
        K = 0.5 * (D1 + D1)
        same(np.asarray(K), 0.5 * (big + big))
        assert XtX.design_finite(K) == bool(np.isfinite(np.asarray(K)).all()) is False
    with np.errstate(over="ignore", invalid="ignore"):
        L = 1e200 * (D1 - D0)
        assert XtX.design_finite(L) == bool(np.isfinite(np.asarray(L)).all()) is False
    Z = np.array([np.inf, 1.0]) * (D0 - D0)
    with np.errstate(invalid="ignore"):
        assert XtX.design_finite(Z) == bool(np.isfinite(np.asarray(Z)).all())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_repeated_columns_nonfinite_and_large():
    # a repeated column does not sum its coefficients when that changes a NaN or overflows
    X = np.array([[np.inf, 1.0], [2.0, 3.0], [1e300, 1.0]])
    D = XtX.from_array(X.copy())
    S = D[:, [0, 0, 1]]
    Xs = X[:, [0, 0, 1]]
    b = np.array([1.0, 0.0, 1.0])
    same(S @ b, Xs @ b)
    # Infinite inputs still propagate. Finite products that overflow
    # separately cancel exactly before the final rounding.
    same(S @ np.array([1e10, -1e10, 1.0]), np.array([np.nan, 3., 1.]))
    V = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    same(quadratic_diagonal(S, V), np.sum((Xs @ V) * Xs, axis=1))
    # within range, the sums of coefficients are kept (up to rounding)
    E = XtX.from_array(np.array([[1.0, 2.0], [3.0, 4.0]]))[:, [1, 1]]
    close(E @ np.array([1.0, 2.0]), [6.0, 12.0])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_repeated_columns_scaled_quadratic_overflow():
    # entries and scales each within range, their product squared beyond it: x s V s x overflows in the
    # dense matrix (Inf - Inf) where summing V first would give 0
    D = XtX.from_array(np.array([[1e90], [1.0]]))
    s = np.array([1e40, 1.0])
    V = np.diag([1e80, -1e80])
    for E in (s * D, s * D - D, s * (D - 0.5 * D)):
        X = np.asarray(E)[:, [0, 0]]
        same(quadratic_diagonal(E[:, [0, 0]], V), np.sum((X @ V) * X, axis=1))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_columns_nonfinite_rows_no_copy_of_selection():
    # every row corrected, a wide selection: products per block, nothing of the subset's size kept
    n, P = 50_000, 100
    X = np.ones((n, P), order="F")
    X[:, 0] = np.inf
    D = XtX.from_array(X)
    S = D[:, list(range(1, P))]
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        out = S @ np.ones(P - 1)
        q = quadratic_diagonal(S, np.eye(P - 1))
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()
    same(out, np.full(n, P - 1.0))
    same(q, np.full(n, P - 1.0))
    # (the parent's own products use blocks of 8 MiB, and a few at once)
    assert peak < n * P * 8 / 2


def test_selected_quadratic_cancellation():
    D = XtX.from_array(np.ones((2, 2)))
    V = np.array([[1e16, 1.], [-1e16, 1.]])
    same(quadratic_diagonal(D[:, [0, 0]], V), [2., 2.])
    # An intermediate sum over two copies of column zero would overflow.
    V = np.zeros((3, 3))
    V[:, 0] = [1e308, -1e308, 1e308]
    same(quadratic_diagonal(D[:, [0, 1, 0]], V), [1e308, 1e308])


def test_narrow_quadratic_memory():
    D = XtX.from_array(np.ones((2, 4000)))
    tracemalloc.start()
    try:
        q = quadratic_diagonal(D[:, [0, 1, 0]], np.eye(3))
        assert tracemalloc.get_traced_memory()[1] < 4 * 2**20
    finally:
        tracemalloc.stop()
    same(q, [3., 3.])


def test_wide_selected_quadratic_panels():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(139, 41))
    cols = rng.permutation(41)[:35]
    V = rng.normal(size=(35, 35))
    # A partial final panel, with and without an exceptional entry.
    for last in (0., 1e110):
        X[-1, cols[0]] = last
        D = XtX.from_array(X)
        A = X[:, cols]
        np.testing.assert_allclose(quadratic_diagonal(D[:, cols], V), ((A @ V) * A).sum(axis=1), atol=1e-12)


def test_selected_final_product_overflow():
    D = XtX.from_array(np.full((2, 2), 1e180))
    V = np.zeros((3, 3))
    V[:, 0] = [1., -1., 1e-18]
    same(quadratic_diagonal(D[:, [0, 1, 0]], V), [np.inf, np.inf])


@pytest.mark.parametrize("offsets", [[0], [0, 0]])
def test_selected_invalid_terms(offsets):
    from XtX import _core
    with pytest.raises(ValueError, match="cover each column"):
        _core.Design(2, 2, [(j, 1, []) for j in offsets])


@pytest.mark.parametrize("large", [1e16, 1e110])
def test_selected_finite_cancellation(large):
    D = XtX.from_array(np.ones((2, 2)))
    V = np.zeros((3, 3))
    V[:, 0] = [large, -large, 1.]
    same(quadratic_diagonal(D[:, [0, 1, 0]], V), [1., 1.])


def test_selected_scalar_component():
    from XtX import _core
    with pytest.raises(ValueError, match="vector or a matrix"):
        _core.Design(1, 1, [(0, 1, [("n", 0, np.array(1.))])])


def test_selected_permuted_cancellation():
    D = XtX.from_array(np.array([[1., 1., 1., np.inf]]))
    V = np.zeros((3, 3))
    V[:, 0] = [1e110, -1e110, 1.]
    same(quadratic_diagonal(D[:, [0, 2, 1]], V), [1.])


def test_repeated_repair_blocks():
    D = XtX.from_array(np.ones((513, 1)))
    B = D[:, np.zeros(1024, dtype=np.int32)]
    assert [len(r) for r, _ in B._blocks(np.arange(513))] == [256, 256, 1]
    narrow = D[:, [0, 0]]
    result = narrow @ np.full((2, 1024), 1e110)
    assert result.shape == (513, 1024)
    np.testing.assert_allclose(result, 2e110)


def test_columns_of_a_bounded_design_do_not_scan_its_rows(setup, monkeypatch):
    from XtX import _algebra

    _, _, D, D1, _ = setup
    J = D1 - D
    monkeypatch.setattr(XtX.DesignCombination, "_finite", None)  # (not called)
    close(J[:, [1, 0]] @ np.array([1.0, 2.0]), np.asarray(J)[:, [1, 0]] @ np.array([1.0, 2.0]))
    assert _algebra._rows_finite(J).all()
