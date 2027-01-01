import numpy as np
from _frames import design_matrix
import pandas as pd

import XtX
from XtX import quadratic_diagonal
from XtX import _rows


def test_scaled_sparse_quad(monkeypatch):
    data = pd.DataFrame({"f": pd.Categorical(np.arange(160))})
    base = design_matrix("0 + f", data)
    scale = np.arange(base.n, dtype=float) - 50
    design = base * scale

    def no_dense(*args, **kwargs):
        raise AssertionError("a sparse quadratic form should use the row kernel")

    monkeypatch.setattr(XtX.Design, "_fill_rows", no_dense)
    monkeypatch.setattr(XtX._core, "fill", no_dense)
    monkeypatch.setattr(_rows, "dense_core", no_dense)
    np.testing.assert_array_equal(quadratic_diagonal(base, np.eye(base.p)), np.ones(base.n))
    np.testing.assert_array_equal(quadratic_diagonal(design, np.eye(base.p)), scale**2)


def test_row_kernels_apply_scales():
    design = design_matrix("x * f", pd.DataFrame({"x": [1., 2., 3.], "f": list("aba")})) * [2., 0., -3.]
    X = design.to_numpy()
    np.testing.assert_array_equal(_rows.mult(design, np.ones((design.p, 1))), X.sum(1)[:, None])
    np.testing.assert_array_equal(_rows.crossprod(design, np.ones((design.n, 1))), X.sum(0)[:, None])
    np.testing.assert_array_equal(design.crossprod(), X.T @ X)
    np.testing.assert_array_equal(_rows.quad(design, np.eye(design.p)), (X**2).sum(1))
    np.testing.assert_array_equal(_rows.finite(design * [1., np.nan, 2.]), [True, False, True])


def test_outer_scale_preserves_the_same_gram_residual_within_a_group():
    zero = XtX.from_array(np.zeros((2, 1)))
    J = np.array([3., 1.]) * (XtX.from_array(np.ones((2, 1))) - zero)
    e = np.finfo(float).eps
    w = np.array([1 + e, -(9 + 8 * e)])
    # The exact sum is 9 * (1 + e) - (9 + 8e). Precomputing s² * w gives
    # zero, while (w * s) * s gives 8e. Both discard part of the input.
    np.testing.assert_array_equal(J.crossprod(weights=w), [[e]])
    np.testing.assert_array_equal(J.crossprod(weights=w, by=[1, 1]), [[[e]]])
    np.testing.assert_array_equal(XtX.gram_diagonal(J, weights=w), [e])
    # With only one outer scale, it is the weight in a three-factor product.
    X = XtX.from_array(np.array([[3.], [1.]])) - zero
    np.testing.assert_array_equal(X.T @ (w * X), [[e]])
    np.testing.assert_array_equal((w * X).T @ X, [[e]])


def test_transpose_weights_multiply_resolved_rows():
    d, residual = 2.**-27, 2.**-53
    x = np.array([1 + d, -(1 - d - residual)])
    scale = np.array([1 - d, 1.])
    data = pd.DataFrame({"x": x})
    dense = XtX.from_array(x[:, None])
    formula = design_matrix("~ 0 + x", data)
    difference = dense - XtX.from_array(np.zeros((2, 1)))
    for D in (dense, formula, difference):
        A = scale * D
        # The first scaled entry rounds to 1 before multiplying by the response.
        np.testing.assert_array_equal(A.T @ scale, [residual])
        np.testing.assert_array_equal(A.T @ np.column_stack((scale, -scale)), [[residual, -residual]])
        sums = XtX.design_statistic(A, by=[1, 1], weights=scale)
        np.testing.assert_array_equal(sums.to_numpy(), [[residual]])


def test_large_weights_do_not_change_the_difference():
    # 3 * ((2^52 + 1) - 2^52) is 3. Scaling each operand first gives 4.
    big = 2.**52
    J = 3 * (XtX.from_array([[big + 1]]) - XtX.from_array([[big]]))
    w = np.array([2.**200])
    np.testing.assert_array_equal(J.T @ w, 3 * w)
    np.testing.assert_array_equal(XtX.gram_diagonal(J, weights=w), 9 * w)
    np.testing.assert_array_equal(J.crossprod(weights=w), [[9 * w[0]]])
    repeated = J[:, [0, 0]]
    np.testing.assert_array_equal(repeated.crossprod(weights=w), np.full((2, 2), 9 * w[0]))
    np.testing.assert_array_equal(quadratic_diagonal(repeated, np.eye(2)), [18.])


def test_scale_bounds_check_both_operands_and_outer_scale():
    from XtX._algebra import _bounded

    d = XtX.from_array(np.ones((3, 1)))
    s = np.array([0., 1e-50, -1e50])
    assert _bounded(d - d)
    assert _bounded((d * s + d * s) * s)
    for unsafe in (np.nan, np.inf, 1e-101, 1e101):
        assert not _bounded(d * unsafe + d)
        assert not _bounded(d + d * unsafe)
        assert not _bounded((d - d) * unsafe)
    # A range proof for one multiplication does not cover a chain.
    assert not _bounded((d * s) * 1. + d)
    assert not _bounded(((d - d) * s) * 1.)
