"""Row scales apply to the preceding value, including a resolved difference."""

import numpy as np
from numpy.testing import assert_array_equal as same
import pytest

import XtX


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def designs(x):
    """A dense array and two independent representations, one with implicit zeros."""
    codes = np.repeat(np.arange(3), 2)
    ref = np.column_stack((x, np.eye(3)[codes] * x[:, None]))
    factors = XtX.from_blocks([
        dict(names=["z"], values=[x]),
        dict(names=list("abc"), codes=codes, values=[x]),
    ], n=len(x))
    return ref, (XtX.from_array(ref), factors)


def check_rows(D, A):
    same(np.asarray(D), A)
    b = np.arange(1., A.shape[1] + 1)
    y = np.arange(1., len(A) + 1)
    same(D @ b, A @ b)
    same(D.T @ y, A.T @ y)
    assert XtX.design_finite(D)


def check_weighted(D, A, w, key, *, pairs=False):
    def expected(mask):
        rows = A[mask]
        if pairs:
            # Consecutive rows are 3v and v. Their exact signed contribution
            # is (9 * (1 + eps) - (9 + 8 * eps)) vv' = eps vv'.
            v = rows[1::2]
            return np.finfo(float).eps * (v.T @ v)
        return rows.T @ (w[mask, None] * rows)

    gram = D.crossprod(weights=w)
    same(gram, D.T @ (w[:, None] * D))
    same(gram, gram.T)
    same(gram, expected(slice(None)))
    grouped = D.crossprod(weights=w, by=key)
    same(grouped, D.crossprod(w * D, by=key))
    same(grouped, grouped.swapaxes(1, 2))
    same(grouped, np.stack([expected(key == k) for k in np.unique(key)]))


@pytest.mark.parametrize("s", [2.**600, 2.**-600])
def test_each_local_scale_rounds_in_order(s):
    A, inputs = designs(s * np.array([1., -2., 3., 1., 2., -1.]))
    a = np.array([1., -1., 2., .5, -2., 1.]) / s
    b = a[::-1]
    rows = [4, 2, 0, 4, 1, 5]
    cols = [3, 0, 3, 1]
    for D in inputs:
        # Multiplying the scales first underflows or overflows. Each
        # successive matrix entry is representable, as is the final row.
        twice = (D * (1 / s)) * (1 / s)
        ref = (A * (1 / s)) * (1 / s)
        check_rows(twice, ref)
        check_rows(s * twice, s * ref)
        twice = (a * D) * b
        ref = (a[:, None] * A) * b[:, None]
        check_rows(twice, ref)
        Y = s * twice[:, cols][rows]
        B = s * ref[:, cols][rows]
        check_rows(Y, B)
        check_weighted(Y, B, np.array([-3., 2., 4., -1., 2., -5.]), np.array([1, 2, 2, 1, 2, 1]))
        # Conversely, an actual overflow or underflow cannot be undone.
        with np.errstate(over="ignore", under="ignore"):
            same(np.asarray((D * s) * (1 / s)), (A * s) * (1 / s))


def test_signed_weight_is_outside_the_existing_row_scales():
    big, eps = 2.**600, np.finfo(float).eps
    A, inputs = designs(np.full(6, big))
    s = big * np.tile([3., 1.], 3)
    w = np.tile([1 + eps, -(9 + 8 * eps)], 3)
    key = np.repeat([1, 2, 1], 2)
    rows = [4, 5, 0, 1, 4, 5, 2, 3]
    cols = [3, 0, 3, 1]
    ref = ((A * (1 / big)) * (1 / big)) * s[:, None]
    for D in inputs:
        X = ((D * (1 / big)) * (1 / big)) * s
        check_weighted(X, ref, w, key, pairs=True)
        check_weighted(X[rows][:, cols], ref[rows][:, cols], w[rows], key[rows], pairs=True)


def test_outer_scales_follow_cancellation_and_selection():
    big = 2.**600
    A, left = designs(big + 2.**548 * np.array([1., 0., 1., 1., 0., 1.]))
    B, right = designs(np.full(6, big))
    cols, rows = [3, 0, 3, 1], [4, 5, 2, 0, 2, 1]
    s = np.array([1., -1., 2., 3., 4., -2.])
    for X, Y in zip(left, right):
        # Scaling either operand overflows. The difference is small enough.
        outer = 2.**424 * (X - Y)
        ref = 2.**424 * (A - B)
        check_rows(outer, ref)
        for joint in (outer[:, cols], 2.**424 * (X[:, cols] - Y[:, cols])):
            final = (joint * (3 * 2.**-972)) * s
            result = (ref[:, cols] * (3 * 2.**-972)) * s[:, None]
            check_rows(final[rows], result[rows])
            check_weighted(final[rows], result[rows], s[rows], np.array([1, 2, 1, 1, 2, 2]))


def test_nonfinite_scales_reach_implicit_zeros():
    A, inputs = designs(np.ones(6))
    scale = np.array([np.inf, -np.inf, np.nan, 1., -1., 0.])
    with np.errstate(invalid="ignore"):
        ref = (A * 2) * scale[:, None]
        for D in inputs:
            X = (D * 2) * scale
            same(np.asarray(X), ref)
            same(X @ np.ones(A.shape[1]), ref.sum(axis=1))
            same(np.asarray(X[:, [3, 0, 3]][[1, 0, 3, 1]]), ref[:, [3, 0, 3]][[1, 0, 3, 1]])
            assert not XtX.design_finite(X)


def test_explicit_weight_does_not_depend_on_shared_scale_memory():
    M = np.array([[2.**600, 2.**-600]] * 2)
    w = np.full(2, 2.**-600)
    s = np.ones(2)
    blocks = [dict(names=[j], values=[M[:, i]]) for i, j in enumerate("xy")]
    for D in (XtX.from_array(M), XtX.from_blocks(blocks, n=2)):
        X = s * D
        for Y in (X, s.copy() * D):
            G = X.crossprod(Y, weights=w)
            same(G, [[2.**601, 2.**-599], [2.**-599, 0.]])
            same(X.T @ (w[:, None] * Y), G)
            same((w[:, None] * X).T @ Y, G)


def test_repeated_columns_and_swapped_weighted_rectangles():
    # The two copies of 3 straddle 5 in the upper triangle. With weight
    # 0.1, (w * 3) * 5 and (w * 5) * 3 differ by one ulp.
    D = XtX.from_array(np.array([[3., 5.], [3., 5.]]))
    A, B = D[:, [0, 1, 0]], D[:, [1, 0]]
    w = np.array([.1, -.05])
    wA, wB = w[:, None] * A, w[:, None] * B
    G = A.T @ wA
    same(G, G.T)
    same(G[0], G[2])
    same(G[0, 1], .75)
    rect = A.T @ wB
    # Another pair of designs can take the products in another order.
    for other in (G[:, [1, 0]], (B.T @ wA).T, (wB.T @ A).T):
        np.testing.assert_allclose(rect, other, rtol=2*np.finfo(float).eps, atol=0)
    by = np.arange(2)
    grouped = A.crossprod(weights=w, by=by)
    same(grouped[:, 0], grouped[:, 2])
    same(grouped[:, 0, 1], [1.5, -.75])
    same(grouped[:, :, [1, 0]], A.crossprod(wB, by=by))
    same(grouped[:, :, [1, 0]], B.crossprod(wA, by=by).swapaxes(1, 2))


def test_weight_recovers_selected_products_outside_binary64_range():
    # The unweighted products overflow in the first row and underflow
    # in the second. Both signed contributions are representable.
    x = np.array([2.**600, 2.**-600])
    D = XtX.from_array(np.column_stack([x, -x]))
    A = D[:, [0, 1, 0]]
    w = np.array([2.**-600, -2.**600])
    signs = np.array([[1., -1., 1.], [-1., 1., -1.], [1., -1., 1.]])
    grouped = A.crossprod(w[:, None] * A, by=np.arange(2))
    same(grouped[0], signs * 2.**600)
    same(grouped[1], signs * -2.**-600)
    same(A.crossprod(weights=w), signs * 2.**600)
