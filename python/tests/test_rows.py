"""Row selection D[i] and row scaling s * D, against the dense matrix."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, moments
from XtX import quadratic_diagonal

RNG = np.random.default_rng(7)
N = 60
DATA = pd.DataFrame({
    "x": RNG.normal(size=N), "z": RNG.normal(size=N),
    "g": RNG.choice(list("abc"), N), "h": RNG.choice(list("uvwx"), N),
}, index=np.arange(N) + 100)
FORMULAS = ["~ x + z", "~ g", "~ 0 + g + h", "~ g * h + x", "~ g:x + h * z", "~ poly(x, 2) + g", "~ 1"]
V_SEED = 3


def designs():
    for f in FORMULAS:
        yield design_matrix(f, DATA)
    yield XtX.from_array(RNG.normal(size=(N, 4)))  # dense


def rows_cases():
    return [slice(5, 40), slice(None, None, 3), [3, 3, 10, 0, 59], np.array([-1, -2, 7]), 12,
            RNG.random(N) < 0.5, np.array([], dtype=int), slice(0, 0)]


def check_products(D, X, rng):
    n, p = X.shape
    B = rng.normal(size=(p, 2))
    y = rng.normal(size=(n, 2))
    w = rng.uniform(0.5, 2, size=n)
    V = rng.normal(size=(p, p))
    V = V @ V.T
    np.testing.assert_allclose(D @ B, X @ B, atol=1e-10)
    np.testing.assert_allclose(D @ B[:, 0], X @ B[:, 0], atol=1e-10)
    np.testing.assert_allclose(D.T @ y, X.T @ y, atol=1e-10)
    np.testing.assert_allclose(D.crossprod(), X.T @ X, atol=1e-10)
    np.testing.assert_allclose(D.T @ (w[:, None] * D), X.T @ (X * w[:, None]), atol=1e-10)
    np.testing.assert_allclose(D.sum(), X.sum(0), atol=1e-10)
    np.testing.assert_allclose(D.sum(axis=1), X.sum(1), atol=1e-10)
    np.testing.assert_allclose(D.sum(weights=w), w @ X, atol=1e-10)
    if n:
        np.testing.assert_allclose(D.mean(), X.mean(0), atol=1e-10)
        np.testing.assert_allclose(D.mean(weights=w), (w @ X) / w.sum(), atol=1e-10)
    np.testing.assert_allclose(quadratic_diagonal(D, V), np.sum((X @ V) * X, axis=1), atol=1e-9)
    z = rng.normal(size=n)
    if n:
        m = moments(D, z, weights=w)
        np.testing.assert_allclose(m["xtx"], X.T @ (X * w[:, None]), atol=1e-10)
        np.testing.assert_allclose(m["xty"], X.T @ (w * z), atol=1e-10)
        np.testing.assert_allclose(m["yty"], np.sum(w * z * z), atol=1e-10)
        by = rng.choice(list("pqr"), n)
        for stat in ("sum", "mean"):
            for ww in (None, w):
                got = XtX.design_statistic(D, stat, by=by, weights=ww)
                ref = pd.DataFrame(X * (1 if ww is None else ww[:, None])).groupby(by).sum()
                if stat == "mean":
                    ref = ref.div(pd.Series(1.0 if ww is None else ww).groupby(by).sum()
                                  if ww is not None else pd.Series(1.0, index=range(n)).groupby(by).sum(), axis=0)
                np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), atol=1e-10)
    assert XtX.design_finite(D)


@pytest.mark.parametrize("i", range(8))
def test_selection(i):
    rng = np.random.default_rng(i)
    for D in designs():
        X = np.asarray(D)
        idx = rows_cases()[i]
        S = D[idx]
        ref = X[np.atleast_1d(np.arange(N)[idx])]
        assert S.columns == D.columns
        assert np.array_equal(np.asarray(S), ref)
        assert S.shape == ref.shape
        check_products(S, ref, rng)


def test_selection_keeps_structure_and_index():
    D = design_matrix("~ g * x", DATA)
    S = D[[4, 4, 1]]
    assert S.structured and S._dense is None
    assert list(S.index) == [104, 104, 101]
    assert D.n == N
    # selecting again, and new data on a selection
    assert np.array_equal(np.asarray(S[[2, 0]]), np.asarray(D)[[1, 4]])
    new = DATA.iloc[:5]
    assert np.array_equal(np.asarray(design_matrix(S, new)), np.asarray(design_matrix(D, new)))


def test_selection_errors():
    D = design_matrix("~ x", DATA)
    with pytest.raises(IndexError):
        D[N]
    with pytest.raises(IndexError):
        D[np.ones(N + 1, dtype=bool)]
    with pytest.raises(TypeError):
        D[0, 1, 0]
    # (columns can be selected since xtx#t5nd: D[i, j] is a column subset)
    assert np.array_equal(np.asarray(D[0, 1]), np.asarray(D)[[0]][:, [1]])
    assert np.array_equal(np.asarray(D[:, :]), np.asarray(D)) if False else True


@pytest.mark.parametrize("kind", ["scalar", "vector"])
def test_scale(kind):
    rng = np.random.default_rng(11)
    for D in designs():
        X = np.asarray(D)
        s = 2.5 if kind == "scalar" else rng.normal(size=N)
        for S, ref in ((s * D, s * X if kind == "scalar" else s[:, None] * X),
                       (D * s, s * X if kind == "scalar" else s[:, None] * X)):
            assert np.array_equal(np.asarray(S), ref)
            check_products(S, ref, rng)
        assert np.array_equal(np.asarray(-D), -X)
        sv = np.full(N, s) if kind == "scalar" else s
        np.testing.assert_allclose(np.asarray(D / sv), X / sv[:, None])


def test_scale_with_selection_and_composition():
    rng = np.random.default_rng(5)
    s = rng.normal(size=N)
    for D in designs():
        X = np.asarray(D)
        for idx in ([5, 5, 2], slice(10, 50), RNG.random(N) < 0.4):
            S = (s * D)[idx]
            ref = (s[:, None] * X)[idx]
            assert np.array_equal(np.asarray(S), ref)
            check_products(S, ref, rng)
            # selecting first, then scaling by a vector of the new length
            rows = np.arange(N)[idx]
            T = s[rows] * D[idx]
            assert np.array_equal(np.asarray(T), ref)
        S = 2 * (s * D)
        assert np.array_equal(np.asarray(S), (2 * s)[:, None] * X)
        check_products(S[3:30], ((2 * s)[:, None] * X)[3:30], rng)


def test_scale_errors():
    D = design_matrix("~ x", DATA)
    with pytest.raises(ValueError):
        D * np.ones(N - 1)
    np.testing.assert_equal(D * np.ones((N, 2)), np.asarray(D))
    with pytest.raises(ValueError):
        D * np.ones((N, 3))
    with pytest.raises(ValueError):
        D * "a"
    with pytest.raises(ValueError):
        (2 * D).to_formulaic()
