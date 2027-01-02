"""Checked dense column sums, grouped scores and their rounding boundaries."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import XtX
from _sums import LEVEL, assert_sums
from XtX import _core


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield request.param
    finally:
        XtX.options(**old)


def _scores(X, u, w):
    return dict(score=X.T @ u, counts=X.T @ w, combined=X.T @ (u + w))


def test_native_singleton_scores_and_late_duplicate(threads):
    n = 8193
    i = np.arange(n)
    x = np.asfortranarray((i[:, None] % 29 + np.arange(5)).astype(float))
    w = (i % 11 - 5).astype(float)
    ops = np.array([[2, 0, -1], [2, 1, -1]], dtype=np.intc)
    records = np.array([[0, 0, -1, 0], [0, 0, -1, 1]], dtype=np.intc)

    def scores(codes):
        return _core.tile_expr((x,), (1., w), ops, records, threads, codes, n)

    codes = np.arange(1, n + 1, dtype=np.intc)
    for order in (codes, np.random.default_rng(41).permutation(codes)):
        unit, weighted = scores(order)
        assert_array_equal(unit[order - 1], x)
        assert_array_equal(weighted[order - 1], x * w[:, None])

    # Equal input and output sizes can hide a duplicate and an empty group.
    codes[-1] = codes[0]
    unit, weighted = scores(codes)
    for got, expected in ((unit, x.copy()), (weighted, x * w[:, None])):
        expected[0] += expected[-1]
        expected[-1] = 0.
        assert_array_equal(got, expected)

    # The native Python entry point requires complete, one-based membership.
    for invalid in (0, -1, n + 1):
        codes[-1] = invalid
        assert scores(codes) is None

    # A duplicate within the shuffled suffix must also fail the permutation check.
    codes[-2:] = n
    unit, weighted = scores(codes)
    for got, expected in ((unit, x), (weighted, x * w[:, None])):
        assert_array_equal(got[-2], 0.)
        assert_array_equal(got[-1], expected[-2] + expected[-1])


def test_singleton_subnormal_ties_round_once(threads):
    tiny = math.ulp(0.)
    x = np.asfortranarray([[.5, 1.5, 2.5], [-.5, -1.5, -2.5]])
    ops = np.array([[2, 0, -1]], dtype=np.intc)
    records = np.array([[0, 0, -1, 0]], dtype=np.intc)
    codes = np.array([2, 1], dtype=np.intc)
    score, = _core.tile_expr((x,), (np.full(2, tiny),), ops, records, threads, codes, 2)
    assert_array_equal(score, [[0., -2*tiny, -2*tiny], [0., 2*tiny, 2*tiny]])


@pytest.mark.parametrize("p", [2, 8])
def test_dense_columns_and_selected_scores(p):
    i = np.arange(16391)
    key, levels = i % 3, [2, 4, 0, 1]
    # Powers of two make each product exact before the independent sum.
    A = np.asfortranarray(np.exp2((i[:, None] + 3 * np.arange(p)) % 11 - 5))
    X = XtX.from_array(A)
    g = XtX.design_groups(X, key, levels={"key": levels})
    u, w = np.sin(i) + .1, (i % 7 - 3).astype(np.int32)

    def reference(v):
        rows = A * v[:, None]
        return np.array([[math.fsum(col) for col in rows[key == k].T] for k in levels])

    unit = reference(np.ones(len(i)))
    assert_array_equal(g.T @ X, unit)
    assert_array_equal(XtX.design_statistic(X, by=g).values, unit)
    step = XtX.design_prepare(_scores, X, coefficients=None, rows=("u", "w"), by=g)
    full = step(u=u, w=w)
    assert_array_equal(full["keys"], levels)
    for name, v in (("score", u), ("counts", w), ("combined", u + w)):
        expected = reference(v)
        direct = XtX.design_statistic(X, by=g, weights=v).values
        repeat = XtX.design_statistic(X, by=g, weights=v).values
        assert_array_equal(direct.view(np.uint64), repeat.view(np.uint64))
        only = step(u=u, w=w, outputs=name)[name]
        assert_array_equal(only.view(np.uint64), full[name].view(np.uint64))
        for got in (direct, only):
            assert_allclose(got, expected, rtol=2.**-26, atol=0., equal_nan=False)


def test_cancellation_and_nonfinite_weights_stay_in_their_group():
    X = XtX.from_array(np.asfortranarray([[1., -2.], [1., -2.], [1., -2.], [0., -1.], [1., 1.]]))
    g = XtX.design_groups(X, [0, 0, 0, 1, 2])
    u = np.array([2.**60, .5, -2.**60, 1., 1.])
    w = np.ones(len(u), dtype=np.int32)
    step = XtX.design_prepare(_scores, X, coefficients=None, rows=("u", "w"), by=g)
    assert_array_equal(step(u=u, w=w, outputs="score")["score"], [[.5, -1.], [0., -1.], [1., 1.]])

    u[3:] = [np.inf, np.nan]
    assert_array_equal(XtX.design_statistic(X, by=g, weights=u).values,
                       [[.5, -1.], [np.nan, -np.inf], [np.nan, np.nan]])
    assert_array_equal(step(u=u, w=w, outputs="counts")["counts"], [[3., -6.], [0., -1.], [1., 1.]])
    with pytest.raises(ValueError, match="non-finite"):
        step(u=u, w=w, outputs="score")


def test_weighted_sum_rounds_within_its_bound():
    e = 2.**-27
    x, w = np.array([1. + e, -1.]), np.array([1. - e, 1.])
    one = np.ones(2)
    assert_sums(XtX.design_statistic(x, weights=w), one, x, w, c=LEVEL)
    assert_array_equal(XtX.design_statistic(x * w), [0.])

    X = XtX.from_array(np.column_stack((np.ones(2), x)))
    g = XtX.design_groups(X, [0, 0])
    selected = X[:, [1, 1]]
    assert_sums(XtX.design_statistic(selected, by=g, weights=w).values, one, np.asarray(selected), w, c=LEVEL)
    assert_array_equal(g.T @ (w[:, None] * selected), [[0., 0.]])


def test_unweighted_means_retry_only_infinite_totals():
    limit = np.finfo(np.float64)
    row = np.array([limit.max, -limit.max, limit.smallest_subnormal, np.inf, -np.inf, np.nan])
    A = np.tile(row, (5, 1))
    X = XtX.from_array(A)
    # Five equal entries have that same mean even when their sum overflows.
    # Rounding the tiny column at the retry scale would change its mean.
    for got in (XtX.design_statistic(A, "mean"), X.mean(), XtX.from_array(A.T).mean(axis=1)):
        assert_allclose(got, row, rtol=limit.eps, atol=0.)

    g = XtX.design_groups(X, [1, 1, 2, 2, 2], levels={"key": [2, 3, 1]})
    expected = np.stack([row, np.full_like(row, np.nan), row])
    for x in (A, X):
        assert_allclose(XtX.design_statistic(x, "mean", by=g).values, expected, rtol=limit.eps, atol=0.)
    cols = [1, 2, 0, 1]
    selected = XtX.design_statistic(X[:, cols], "mean", by=g)
    assert selected.columns == [X.columns[j] for j in cols]
    assert_allclose(selected.values, expected[:, cols], rtol=limit.eps, atol=0.)
    assert_array_equal(X[:, [0, 0]].mean(axis=1), A[:, 0])
    assert_array_equal(X[:, []].mean(axis=1), np.full(X.n, np.nan))
    assert_array_equal(X[:0].mean(), np.full(X.p, np.nan))


def test_grouped_columns_cancel_within_their_bound_and_tail():
    d = 2.**-27
    # Each group has two rows with a product rounding to 1 before
    # scaling. Cover complete column batches and a short tail.
    scales = np.exp2(np.arange(19) - 9)
    X = XtX.from_array(np.asfortranarray(np.outer([1 + d, -1., -1., 1 + d], scales)))
    g = XtX.design_groups(X, [0, 1, 0, 1])
    w = np.array([1 - d, 1., 1., 1 - d])
    groups = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    assert_sums(XtX.design_statistic(X, by=g, weights=w).values, groups, np.asarray(X), w, c=LEVEL)


def test_cluster_strip_zeros_cancellation_and_underflow():
    # One large cluster of zeros, two cancellations and a singleton.
    key = np.zeros(16385, dtype=int)
    key[:8] = [1, 1, 1, 2, 2, 3, 4, 4]
    x = np.zeros(len(key))
    x[:8] = [2.**60, 1., -2.**60, 7., -7., 1e-165, 1e-165, 1e-165]
    w = np.ones(len(key))
    w[6:8] = 2.**-527
    X = XtX.from_array(np.asfortranarray(np.tile(x[:, None], (1, 17))))
    g = XtX.design_groups(X, key)
    # Each half rounds to zero, but their exact sum rounds up. Both are allowed.
    tiny = np.nextafter(0., 1.)
    assert x[6] * w[6] == 0. and (2 * x[6]) * w[6] == tiny
    expected = np.tile([[0.], [1.], [0.], [1e-165], [0.]], (1, 17))
    got = XtX.design_statistic(X, by=g, weights=w).values
    assert_array_equal(got[:-1], expected[:-1])
    assert_sums(got[-1], key == 4, np.asarray(X), w, c=LEVEL)
    assert_array_equal(g.T @ (w[:, None] * X), expected)
