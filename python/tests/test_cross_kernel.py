"""Products of two designs: the core chooses between the sums by cell of the pairs of terms and the entries of the rows,
for both languages (as r/inst/tinytest/test_cross_kernel.R)."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

from XtX import _core
from XtX._algebra import _cross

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


def test_the_core_declines(data, designs):
    x, xf = designs[0], designs[2]
    assert _cross(x, xf, None) is not None
    assert _cross(designs[10], designs[11], None) is None  # (many cells per row)
    assert _cross(x * 1e200, xf, None) is None
    assert _cross(x, xf, np.full(N, 1e200)) is None
    assert _cross(design_matrix("~ x", data.assign(x=1e200 * data.x)), xf, None) is None
    bad = data.copy()
    bad.loc[3, "x"] = np.nan
    D = design_matrix("~ x", bad, na_action="ignore")
    assert _cross(D, xf, None) is None
    assert np.isnan((D.T @ xf)[1]).all()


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
            near(_core.cross(C, D, None, 1), A, B)
            near(_core.cross(C, D, w, 1), A, B, w)
