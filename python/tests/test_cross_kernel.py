"""Products of two designs against dense references, including scaled and overlapping terms."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

from XtX import _core
from XtX._plan import primitive_matrices

N = 600
FORMULAS = ["~ x", "~ 0 + x", "~ x * f", "~ 0 + f:x", "~ z + h", "~ g * h", "~ x + I(x**2) + b", "~ 1", "~ f * h * x",
            "~ f:h + z:g", "~ x + t", "~ z + u", "~ x + C(f, contr.sum)"]


@pytest.fixture(scope="module")
def data():
    r = np.random.default_rng(1882)
    return pd.DataFrame({"x": r.normal(size=N), "z": 1e3 * r.normal(size=N), "b": r.random(N) > 0.5,
                         "f": pd.Categorical(r.integers(0, 5, N)), "g": pd.Categorical(r.integers(0, 40, N)),
                         "h": pd.Categorical(r.integers(0, 3, N)), "t": pd.Categorical(np.arange(N) % 300),
                         "u": pd.Categorical(r.integers(0, 300, N), categories=range(300))})


@pytest.fixture(scope="module")
def designs(data):
    return [design_matrix(f, data) for f in FORMULAS]


def near(got, a, b, w=None):
    wb = b if w is None else w[:, None] * b
    scale = np.abs(a).T @ np.abs(wb) + 1e-300
    assert got.shape == (a.shape[1], b.shape[1])
    assert np.max(np.abs(got - a.T @ wb) / scale) < 1e-13


@pytest.mark.parametrize("i", range(len(FORMULAS)))
def test_every_pair(designs, i):
    r = np.random.default_rng(i)
    w, s = r.random(N), r.normal(size=N)
    A, a = designs[i], np.asarray(designs[i])
    for B in designs:
        b = np.asarray(B)
        near(A.T @ B, a, b)
        near(A.crossprod(B, weights=w), a, b, w)
        near((s[:, None] * A).T @ B, a, b, s)
        near((s[:, None] * A).T @ (w[:, None] * B), a, b, s * w)


def test_same_design_is_symmetric(designs):
    w = np.random.default_rng(3).random(N)
    for D in designs:
        G = D.T @ (w[:, None] * D)
        np.testing.assert_array_equal(G, G.T)
        np.testing.assert_array_equal(G, D.crossprod(weights=w))


def test_extreme_and_missing_operands(data, designs):
    x, xf = designs[0], designs[2]
    w = np.full(N, 1e200)
    for a in (x * w, design_matrix("~ x", data.assign(x=w * data.x))):
        near(a.T @ xf, np.asarray(a), np.asarray(xf))
    near(x.crossprod(xf, weights=w), np.asarray(x), np.asarray(xf), w)
    bad = data.copy()
    bad.loc[3, "x"] = np.nan
    D = design_matrix("~ x", bad, na_action="ignore")
    assert np.isnan((D.T @ xf)[1]).all()


def test_multiple_scales_keep_signed_residuals():
    data = pd.DataFrame({"x": np.ones(3)})
    X, Y = design_matrix("~ 0 + x", data), design_matrix("~ 1", data)
    s, t = np.full(3, 2.), np.array([2.**59, .5, -2.**59])
    w = np.array([.5, 2., .5])
    for right in (X, Y):
        a, b = s * X, t * right
        np.testing.assert_array_equal(a.T @ b, [[1.]])
        np.testing.assert_array_equal(a.crossprod(b, weights=w), [[2.]])
        np.testing.assert_array_equal(a.crossprod(b, weights=w, by=[1, 1, 1]), [[[2.]]])


def test_scales_that_cannot_be_multiplied_together():
    # The scaled columns are finite even though the product of scales
    # alone would overflow on one row and underflow on the other.
    s = np.array([2.**600, 2.**-600])
    X = design_matrix("~ 0 + x", pd.DataFrame({"x": 1 / s}))
    A, B = s * X, (s * np.array([.5, 2.])) * X
    np.testing.assert_array_equal(A.crossprod(B, weights=[2., -1.]), [[-1.]])
    np.testing.assert_array_equal(A.crossprod(), [[2.]])


def test_explicit_weights_multiply_the_scaled_entries():
    # The first scaled entry rounds to 1. Folding the scale into w before
    # forming that entry instead loses the residual, even in the safe range.
    d = 2.**-27
    residual = 2.**-53
    data = pd.DataFrame({"x": [1 + d, -(1 - d - residual)]})
    w = np.array([1 - d, 1.])
    A = w * design_matrix("~ 0 + x", data)
    B = design_matrix("~ 1", data)
    np.testing.assert_array_equal(A.crossprod(B, weights=w), [[residual]])
    np.testing.assert_array_equal(B.crossprod(A, weights=w), [[residual]])
    np.testing.assert_array_equal(A.T @ (w * B), [[residual]])
    np.testing.assert_array_equal((w * B).T @ A, [[residual]])


def test_sums_by_group_decline(data):
    """Tables much larger than the sums: the row entries give the same sums."""
    two = pd.DataFrame({k: pd.Categorical((np.arange(N) // m) % 2) for m, k in enumerate("abce", 1)})
    D = design_matrix("~ a * b * c * e", two)
    codes = np.arange(1, N + 1, dtype=np.int32)
    X = np.asarray(D)
    for G in (1000, 1_000_000):
        sums = _core.gsum(D._core_design(), codes, G, None, 1)
        assert (sums is None) == (G == 1_000_000)
        from XtX._design import _group_sums

        S = _group_sums(D, codes, G, None)
        if sums is not None:
            np.testing.assert_array_equal(sums, S)
        np.testing.assert_array_equal(S[:N], X)
        assert not S[N:].any()


def test_factors_that_share_their_codes_and_order_of_components():
    """Two factors of one design with the same array of codes, and x:f against f:x with the same arrays. No design
    from a formula shares them (each has its own codes), so the terms are given to the core as they are."""
    r = np.random.default_rng(2)
    codes, w = r.integers(1, 4, N).astype(np.int32), r.random(N)
    x = np.asfortranarray(r.normal(size=(N, 2)))
    f = ("f", 0, codes, np.asfortranarray(r.normal(size=(3, 2))))
    g = ("f", 1, codes, np.asfortranarray(r.normal(size=(3, 3))))
    m = ("n", 2, x)
    terms = [([(0, 2, [f])], 2), ([(0, 2, [f]), (2, 3, [g])], 5), ([(0, 6, [f, g])], 6), ([(0, 6, [g, f])], 6),
             ([(0, 4, [m, f])], 4), ([(0, 4, [f, m])], 4), ([(0, 12, [g, m, f])], 12)]
    for a, p in terms:
        for b, q in terms:
            C, D = _core.Design(N, p, a), _core.Design(N, q, b)
            A, B = _core.fill(C, 1), _core.fill(D, 1)
            near(primitive_matrices((C, D), "cross", None, 1), A, B)
            near(primitive_matrices((C, D), "mixed", w, 1), A, B, w)
