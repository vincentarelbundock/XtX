"""Symmetry, intercept margins and exceptional replay in mapped products."""
import numpy as np
from numpy.testing import assert_array_equal

import XtX
from _sums import assert_sums


def indicator(codes):
    return XtX.from_blocks([
        dict(names=["intercept"]),
        dict(names=["f"], codes=np.array(codes), positions=[1]),
    ], n=len(codes))


def test_repaired_pair_and_unaffected_group():
    X = indicator([1] * 32)
    by = XtX.design_groups(X, np.repeat([0, 1], 16))
    big = np.finfo(float).max
    for terms, expected in [([big, big, -big], big), ([big, big, -big, -big, 1.], 1.)]:
        weights = np.r_[terms, np.zeros(16 - len(terms)), np.ones(16)]
        gram = X.crossprod(weights=weights, by=by)
        assert_array_equal(gram[0], np.full((2, 2), expected))
        assert_array_equal(gram[1], np.full((2, 2), 16.))


def test_intercept_overflow_and_nonfinite_structural_zero():
    X = indicator([0, 1] * 16)
    big = np.finfo(float).max
    assert_array_equal(X.crossprod(weights=np.r_[big, big, np.zeros(30)]),
                       [[np.inf, big], [big, big]])
    assert_array_equal(X.crossprod(weights=np.r_[np.inf, np.ones(31)]),
                       [[np.inf, np.nan], [np.nan, np.nan]])


def test_repaired_pair_keeps_group_and_column_offsets():
    # The upper mark and its transpose are farther apart than one
    # exact strip on LP64. A second group must keep its own offsets.
    p = 411
    X = XtX.from_blocks([
        dict(names=["intercept"]),
        dict(names=[str(i) for i in range(p - 1)], codes=np.full(6, p - 2),
             positions=list(range(p - 1))),
    ], n=6)
    by = XtX.design_groups(X, [0, 0, 0, 1, 1, 1])
    big = np.finfo(float).max
    gram = X.crossprod(weights=np.array([1., 2., 3., big, big, -big]), by=by)
    expected = np.zeros((2, p, p))
    for k, value in enumerate((6., big)):
        expected[k][np.ix_([0, p - 1], [0, p - 1])] = value
    assert_array_equal(gram, expected)


def test_cancelled_columns_around_one_with_disjoint_support():
    # The two large weights cancel in columns a and c. Column b has
    # disjoint support, so its cells stay exact.
    X = XtX.from_blocks([
        dict(names=["a"], values=[np.array([1., 1., 1., 0.])]),
        dict(names=["b"], values=[np.array([0., 0., 0., 1.])]),
        dict(names=["c"], values=[np.array([1., 2., 1., 0.])]),
    ], n=4)
    w = np.array([2.**100, 1., -2.**100, 3.])

    def gram(X, w):
        return dict(H=X.T @ (w[:, None] * X))

    step = XtX.design_prepare(gram, X, coefficients=None, rows="w")
    for H in (X.T @ (w[:, None] * X), step(w=w)["H"]):
        assert_array_equal(H, H.T)
        assert_array_equal(H[1], [0., 3., 0.])
        assert_sums(H, np.asarray(X), np.asarray(X), w)
