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
def test_grouped_matrix_term_keeps_dense_row_order(threads_count):
    XtX.options(threads=threads_count)
    z = np.zeros((65539, 4))
    z[[0, 2048, 2049]] = np.array([1e16, -1e16, 1.])[:, None]
    z[3::4, 2] = np.nan
    z[3, 3] = np.inf
    key = (np.arange(len(z)) % 4 == 3).astype(int)
    X = matrix_term(z)
    groups = XtX.design_groups(X, key)
    sums = np.zeros((2, 4))
    np.add.at(sums, key, z)
    np.testing.assert_array_equal(groups.T @ X, sums)
    np.testing.assert_array_equal(XtX.design_statistic(X, "mean", by=groups).values,
                                  sums / np.bincount(key)[:, None])
