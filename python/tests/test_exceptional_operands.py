"""Cells that are not finite, and worker panels shared by several results (review of the accuracy contract)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix

H = np.finfo(float).max


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    yield request.param
    XtX.options(**old)


@pytest.mark.parametrize("n", [256, 5000])
def test_packed_columns_of_an_earlier_result(n):
    X = design_matrix("~ x", pd.DataFrame(dict(x=np.arange(n) % 7 + 2.)))
    Y = XtX.from_array(np.asfortranarray(np.arange(32. * n).reshape(n, 32) % 5))
    def products(X, Y):
        return dict(a=X.T @ X, b=X.T @ Y)

    plan = XtX.design_compile(products, designs=("X", "Y"), coefficients=None)
    step = plan.bind({"X": X, "Y": Y})
    want = np.asarray(X).T @ np.asarray(Y)
    np.testing.assert_array_equal(step()["b"], want)
    np.testing.assert_array_equal(step(outputs="b")["b"], want)


def test_small_normal_terms_of_a_level_cancel():
    X = design_matrix("~ 0 + f", pd.DataFrame(dict(f=pd.Categorical(["a"] * 3))))
    w = np.array([2.**-969, 2.**-1022, -2.**-969])
    assert (X.T @ w)[0] == X.crossprod(weights=w)[0, 0] == 2.**-1022


def test_an_exact_overflow_is_kept_beside_a_missing_value():
    X = XtX.from_array(np.asfortranarray([[H, np.nan], [-H, 1.], [H, 1.]]))
    np.testing.assert_array_equal(X.T @ np.full(3, 2.), [np.inf, np.nan])


def test_exceptional_gram_follows_the_host():
    x, w = np.array([[.25, 2.], [np.inf, -1.]]), np.array([H, 1.])
    with np.errstate(all="ignore"):
        want = np.array([[sum(a * (v * b) for a, v, b in zip(x[:, i], w, x[:, j])) for j in range(2)] for i in range(2)])
    np.testing.assert_array_equal(XtX.from_array(np.asfortranarray(x)).crossprod(weights=w), want)


def test_infinite_weight_of_rows_of_zeros():
    X = XtX.from_array(np.zeros((600, 2), order="F"))
    w = np.ones(600)
    w[7] = np.inf
    assert np.isnan(X.crossprod(weights=w)).all()
    assert np.isnan(X.crossprod(XtX.from_array(np.ones((600, 3), order="F")), weights=w)).all()


def test_quadratic_form_with_coefficients_that_overflow_together():
    X = design_matrix("~ x + z", pd.DataFrame(dict(x=[1., 1.], z=[1., 1.])))
    V = np.array([[0., H, -H], [H, 1., 0.], [-H, 0., 0.]])
    np.testing.assert_array_equal(XtX.quadratic_diagonal(X, V), [1., 1.])


@pytest.mark.parametrize("dense", [False, True])
def test_zero_coefficients_meet_an_infinite_value(dense):
    X = design_matrix("~ x", pd.DataFrame(dict(x=[np.inf, 1.])))
    X = XtX.from_array(np.asfortranarray(np.asarray(X))) if dense else X
    np.testing.assert_array_equal(X @ np.zeros(2), [np.nan, 0.])


@pytest.mark.parametrize("side", [0, 1])
def test_infinite_value_against_columns_of_zeros(side):
    A, B = np.ones((600, 3), order="F"), np.zeros((600, 2), order="F")
    A[500, 1] = np.inf
    want = np.zeros((3, 2))
    want[1] = np.nan
    X, Y = (XtX.from_array(M) for M in ((A, B) if side == 0 else (B, A)))
    np.testing.assert_array_equal(X.T @ Y, want if side == 0 else want.T)
