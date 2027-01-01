"""Borrowed Gram operands should only pack the source columns in use."""

import numpy as np
from numpy.testing import assert_array_equal as same
import pytest

import XtX


@pytest.fixture(autouse=True)
def threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("layout", ["C", "float32", "strided", "unaligned"])
def test_pack_distinct_columns_only_and_refresh_borrowed_data(layout, monkeypatch):
    from XtX import _rows

    n, p = 7, 32
    if layout == "unaligned":
        a = np.ndarray((n, p), buffer=bytearray(n * p * 8 + 1), offset=1, order="F")
    elif layout == "strided":
        a = np.empty((n, 2 * p))[:, ::2]
    elif layout == "float32":
        a = np.empty((n, p), dtype=np.float32, order="F")
    else:
        a = np.empty((n, p))
    a.fill(np.nan)
    a[:, [3, 19, 29]] = np.arange(3 * n).reshape(n, 3) - 7
    D = XtX.Design(dense=a)
    i, j = [29, 3, 29], [19, 3, 19]
    S = D[:, i]
    w = np.arange(n, dtype=float) - 2
    dense_core = _rows.dense_core
    packed = []

    def narrow(matrix):
        packed.append(matrix.shape[1])
        assert matrix.shape[1] <= 2
        return dense_core(matrix)

    monkeypatch.setattr(_rows, "dense_core", narrow)
    left = a[:, i].astype(float)
    same(S.T @ (w[:, None] * D)[:, i], left.T @ (w[:, None] * left))
    assert sum(packed) == 2
    # These two selections have the same repeat pattern but different sources.
    same(S.T @ D[:, j], left.T @ a[:, j])
    same(S.T @ D[:, [3, 29, 29]], left.T @ left[:, [1, 0, 2]])
    a[0, 29] = -31
    left = a[:, i].astype(float)
    same(S.crossprod(), left.T @ left)
    assert D[:, []].crossprod().shape == (0, 0)


def test_borrowed_grouped_gram_preserves_scale_rounding_and_last_weight():
    big, e = 2.**600, 2.**-27
    a = np.zeros((4, 12))
    a[:, 9] = big * np.tile([1. + e, -1.], 2)
    a[:, 1] = big
    D = XtX.Design(dense=a)
    # Precombining the first two scales would give zero. Rounding the
    # weighted column before the dot would erase the residual as well.
    S = (((D * (1 / big)) * (1 / big)) * big)[:, [9, 1, 9]]
    by = np.repeat([0, 1], 2)
    w = np.tile([1. - e, 1.], 2)
    G = S.crossprod(w[:, None] * S, by=by)
    same(G, S.crossprod(weights=w, by=by))
    same(G, G.swapaxes(1, 2))
    same(G[:, 0], G[:, 2])
    same(G[:, 0, 1], [-e * e, -e * e])


def test_narrow_mixed_sum_applies_outer_scales_after_cancellation():
    names = list("abcdefg")
    codes = np.array([5, 1, 3, 1])
    Y = XtX.from_blocks([dict(names=names, codes=codes)], n=len(codes))
    big = 2.**600
    a = big * np.eye(len(names))[codes]
    a[0, 5] += 2.**548
    a[1, 1] -= 2.**548
    a[:, 6] = np.inf
    X = XtX.Design(dense=a, names=names)
    S = (((X - big * Y) * 2.**424) * 2.**-972)[:, [5, 1, 5]]
    want = np.array([[1., 0., 1.], [0., -1., 0.], [0., 0., 0.], [0., 0., 0.]])
    same(S.crossprod(), want.T @ want)
    # A zero in the selected columns must still encounter an infinite scale.
    scale = np.array([1., 1., np.inf, 1.])
    same((scale * S).crossprod(), np.full((3, 3), np.nan))
