"""Borrow numeric blocks internally without exposing formula storage."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX


@pytest.fixture(autouse=True)
def threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def matrix_term(z):
    data = pd.DataFrame({"row": np.arange(len(z))})
    return design_matrix("~ 0 + Z", data, context={"Z": z}, na_action="ignore")


def test_formula_dense_conversion_is_independent():
    z = np.arange(28.).reshape(7, 4)
    X = matrix_term(z)
    block = X._matrix_view()
    assert np.shares_memory(X._fill_rows(2, 5), block)
    with pytest.raises(ValueError, match="without a copy"):
        X.__array__(copy=False)
    for out in (X.to_numpy(), np.asarray(X), X.__array__(copy=True)):
        np.testing.assert_array_equal(out, z)
        assert not np.shares_memory(out, block)
        out[:] = -1
    np.testing.assert_array_equal(np.asarray(X), z)
    w = np.arange(7.)[:, None]
    np.testing.assert_array_equal(np.asarray(w * X), w * z)
    np.testing.assert_array_equal(np.asarray(X[[5, 0, 5]]), z[[5, 0, 5]])


def test_readonly_borrowed_column():
    x = np.arange(9.)
    x.flags.writeable = False
    X = XtX.from_blocks([dict(names=["x"], values=[x])], n=len(x))
    X.to_numpy()[:] = -1
    np.testing.assert_array_equal(np.asarray(X)[:, 0], x)
    assert not x.flags.writeable
    np.testing.assert_array_equal(XtX.design_groups(X, np.arange(9) % 2).T @ X, [[20.], [16.]])


@pytest.mark.parametrize("threads_count", [1, 4])
def test_grouped_matrix_term_keeps_cancellation_and_missing_values(threads_count):
    XtX.options(threads=threads_count)
    z = np.zeros((65539, 4))
    z[[0, 2048, 2049]] = np.array([1e16, 1., -1e16])[:, None]
    z[3::4, 2] = np.nan
    z[3, 3] = np.inf
    key = (np.arange(len(z)) % 4 == 3).astype(int)
    X = matrix_term(z)
    groups = XtX.design_groups(X, key)
    sums = np.array([[1., 1., 1., 1.], [0., 0., np.nan, np.inf]])
    np.testing.assert_array_equal(groups.T @ X, sums)
    np.testing.assert_array_equal(XtX.design_statistic(X, "mean", by=groups).values,
                                  sums / np.bincount(key)[:, None])


@pytest.mark.parametrize("threads_count", [1, 4])
def test_matrix_term_sparse_and_sweep(threads_count):
    from scipy.sparse import csc_matrix

    XtX.options(threads=threads_count)
    i = np.arange(32771)
    z = np.column_stack((i % 3, np.zeros(len(i)), i / 7))
    z[[0, 2, 8191, 29999], 0] = [-0., np.nan, np.inf, -np.inf]
    X = matrix_term(z)
    actual, expected = X.to_sparse(), csc_matrix(z)
    for attr in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(actual, attr), getattr(expected, attr))
    stats = np.array([2., 0., np.nan])
    with np.errstate(invalid="ignore", divide="ignore"):
        for op, fn in zip("-+*/", (np.subtract, np.add, np.multiply, np.divide)):
            result = XtX.design_sweep(X, stats, op)
            np.testing.assert_array_equal(result, fn(z, stats))
            assert not np.shares_memory(result, X._matrix_view())
    np.testing.assert_array_equal(np.asarray(X), z)
