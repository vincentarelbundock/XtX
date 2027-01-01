"""Group presentation, cached counts and row order across local consumers."""

import pickle

import numpy as np
import pytest

import XtX
from XtX import _groups


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def test_categorical_vector_ranks_observed_levels_only(monkeypatch):
    pd = pytest.importorskip("pandas")
    X = np.arange(12.).reshape(6, 2)
    key = pd.Categorical(["z", "b", "a", "a", "a", "z"], categories=["z", "unused", "b", "a"])
    groups = XtX.design_groups(X, key)
    np.testing.assert_array_equal(groups.counts, [2, 1, 3])

    def unexpected(*args, **kwargs):
        pytest.fail("expanded row labels or recomputed available counts")

    with monkeypatch.context() as guard:
        guard.setattr(_groups._Coded, "values", unexpected)
        guard.setattr(np, "bincount", unexpected)
        bare = XtX.design_statistic(X, "mean", by=key)
        explicit = XtX.design_statistic(X, "mean", by=groups)
        sizes = XtX.design_statistic(X, "nobs", by=key)
    assert list(bare.index) == ["a", "b", "z"]
    assert list(explicit.index) == ["z", "b", "a"]
    np.testing.assert_array_equal(bare.values, [[6., 7.], [2., 3.], [5., 6.]])
    np.testing.assert_array_equal(bare.values, explicit.values[::-1])
    np.testing.assert_array_equal(sizes.values, [[3, 3], [1, 1], [2, 2]])
    with pytest.raises(ValueError, match="missing"):
        XtX.design_statistic(X, "sum", by=pd.Categorical(["a"] * 5 + [None]))


def test_weighted_means_keep_the_partition_for_both_totals():
    X = np.tile([[2., 3.], [4., -2.]], (4, 1))
    key = np.tile([2, 1], 4)
    w = np.repeat([2.**54, 1., -2.**54, 1.], 2)
    g = XtX.design_groups(X, key, levels={"key": [2, 3, 1]})
    expected = np.array([[2., 3.], [np.nan, np.nan], [4., -2.]])
    for by in (g, pickle.loads(pickle.dumps(g))):
        mean = XtX.design_statistic(X, "mean", by=by, weights=w)
        np.testing.assert_array_equal(mean.values, expected)
        np.testing.assert_array_equal(by @ mean, X)
    np.testing.assert_array_equal(XtX.design_statistic(X, "mean", by=key, weights=w).values, expected[[2, 0]])


def test_grouping_column_subsets_and_combinations_retains_all_orders():
    X = XtX.from_array(np.arange(8.).reshape(4, 2), names=["a", "b"])
    Y = XtX.from_array(np.arange(8., 16.).reshape(4, 2), names=["a", "b"])
    selected = X[[3, 2, 0]]
    g = XtX.design_groups(selected[:, [0]], [1, 2, 1])
    np.testing.assert_array_equal(g.T @ selected[:, [1]], [[8.], [5.]])
    together = XtX.design_groups(selected - Y[[3, 2, 0]], [1, 2, 1])
    for other in (X, Y):
        with pytest.raises(ValueError, match="row"):
            together.T @ other[[0, 2, 3]]
    with pytest.raises(ValueError, match="row"):
        XtX.design_groups(selected - X[[0, 2, 3]], [1, 2, 1])


def test_ordered_raw_sums_agree_with_a_wrapped_matrix():
    n = 65539
    X = np.zeros((n, 2))
    X[[0, 2048, 2049]] = [[1e16, 3.], [-1e16, 4.], [1., 5.]]
    g = XtX.design_groups(X, np.ones(n, dtype=np.int32))
    expected = np.array([[1., 12.]])
    np.testing.assert_array_equal(g.T @ X, expected)
    np.testing.assert_array_equal(g.T @ X[:, 0], expected[:, 0])
    np.testing.assert_array_equal(g.T @ XtX.from_array(X), expected)
