"""design_row_groups() (internal): groups of identical rows, against a numpy oracle."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX._rowgroups import design_row_groups

RNG = np.random.default_rng(272)
N = 600
BASE = pd.DataFrame({
    "x": np.round(RNG.normal(size=30), 1), "z": np.round(RNG.normal(size=30), 2),
    "f": RNG.choice(list("abcd"), 30), "g": RNG.choice(list("uvw"), 30),
})
DATA = BASE.iloc[RNG.integers(0, 30, N)].reset_index(drop=True)
FORMULAS = ["~ x", "~ x * f", "~ f:g + z", "~ 0 + f", "~ x + z + f * g", "~ 1", "~ poly(x, 2) + g"]


def oracle(X):
    """Groups of identical rows of the dense matrix, by np.unique."""
    _, first, inv = np.unique(X, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    order = np.argsort(first)            # in order of first appearance
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    codes = rank[inv]
    return codes, np.sort(first), np.bincount(codes)


def check(D, X):
    g = design_row_groups(D)
    codes, first, counts = oracle(X)
    np.testing.assert_array_equal(g.codes, codes)
    np.testing.assert_array_equal(g.first, first)
    np.testing.assert_array_equal(g.counts, counts)
    assert g.codes.dtype == np.int32 and g.first.dtype == np.int32
    assert g.U == len(first) == len(g)
    # expanding one row per group gives back the matrix
    np.testing.assert_array_equal(X[g.first][g.codes], X)
    assert g.counts.sum() == D.n and (g.codes[g.first] == np.arange(g.U)).all()
    return g


@pytest.mark.parametrize("formula", FORMULAS)
def test_matches_oracle(formula):
    D = XtX.design_matrix(formula, DATA)
    g = check(D, np.asarray(D))
    assert g.U <= 30


def test_scales():
    D = XtX.design_matrix("~ x * f", DATA)
    w = np.tile([1.0, 2.0, 3.0, 0.5], N // 4)
    check(D * w, np.asarray(D * w))
    # a constant scale does not split groups
    assert design_row_groups(D * 2.0).U == design_row_groups(D).U
    # a scale that differs within a design group does
    s = np.arange(1, N + 1, dtype=float)
    assert design_row_groups(D * s).U == N
    # row subsets and negation
    check(D[10:300], np.asarray(D)[10:300])
    check(-D, np.asarray(-D))


def test_zero_and_negative_zero_differ():
    d = pd.DataFrame({"x": [0.0, -0.0, 0.0, 1.0]})
    g = design_row_groups(XtX.design_matrix("~ x", d))
    # the bits differ: -0 is its own group, as in R
    assert g.U == 3 and list(g.codes) == [0, 1, 0, 2]


def test_dense_and_edge_cases():
    A = RNG.integers(0, 3, size=(50, 2)).astype(float)
    check(XtX.design_matrix(A), A)
    d = pd.DataFrame({"x": np.arange(5.0), "f": list("ababa")})
    g = design_row_groups(XtX.design_matrix("~ f", d))
    assert list(g.codes) == [0, 1, 0, 1, 0] and list(g.first) == [0, 1] and list(g.counts) == [3, 2]
    g = design_row_groups(XtX.design_matrix("~ 1", d))
    assert g.U == 1 and list(g.counts) == [5]
    g = design_row_groups(XtX.design_matrix("~ x", d.iloc[:0]))
    assert g.U == 0 and len(g.codes) == 0


def test_large_distinct():
    # many distinct rows: the hash table (128 slots at first) grows
    n = 2000
    d = pd.DataFrame({"x": RNG.normal(size=n), "f": RNG.choice(list("abc"), n)})
    D = XtX.design_matrix("~ x + f", d)
    g = design_row_groups(D)
    assert g.U == n and (g.codes == np.arange(n)).all()


def test_nan_keys():
    # a dense design is grouped by the bits of its entries: NaN equals NaN
    A = np.array([[np.nan, 1.0], [1.0, 1.0], [np.nan, 1.0], [1.0, np.nan]])
    g = design_row_groups(XtX.design_matrix(A))
    assert list(g.codes) == [0, 1, 0, 2]
