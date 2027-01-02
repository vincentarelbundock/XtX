"""Selected scores observe the selected columns, before and after a full product."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from _frames import design_matrix

import XtX


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield
    finally:
        XtX.options(**old)


def mixed(slopes):
    f = np.arange(160) % 4
    x = np.array([1., 2., 3., -4.])[f]
    x[5], x[6] = 3., -3.
    X = design_matrix("~ x * f" if slopes else "~ x + f", pd.DataFrame(dict(x=x, f=pd.Categorical(f))))
    indicators = f[:, None] == [1, 2, 3]
    A = np.column_stack((np.ones(len(f)), x, indicators))
    if slopes:
        A = np.column_stack((A, x[:, None] * indicators))
    return X, A


def exact_score(A, u):
    # Each dot rounds only after cancellation, including products outside binary64.
    rows = np.flatnonzero(u)
    return [float(sum(Fraction(float(col[i])) * Fraction(float(u[i])) for i in rows)) for col in A.T]


@pytest.mark.parametrize("slopes", [False, True])
def test_selected_score_cold_and_warm(slopes):
    X, A = mixed(slopes)
    cols = [5, 4, 1, 5, 2, 0, 6] if slopes else [4, 1, 2, 4, 0]
    S = X[:, cols]
    u = np.zeros(len(A))
    big = np.finfo(float).max
    # Rows 1 and 9 cancel after multiplying by x=2. Level 1 retains row 5.
    u[[1, 5, 9, 2, 7]] = [big, 1., -big, 4., -5.]
    ref = exact_score(A[:, cols], u)
    assert_array_equal(S.T @ u, ref)
    assert_array_equal(X.T @ np.ones(len(A)), A.sum(axis=0))
    assert_array_equal(S.T @ u, ref)
    assert_array_equal(S.T @ -u, -np.asarray(ref))
    ordinary = np.arange(len(A)) % 7 - 3.
    assert_array_equal(S.T @ ordinary, A[:, cols].T @ ordinary)


def test_unselected_overflow_and_nonfinite_response():
    X, A = mixed(True)
    cols = [7, 2, 1, 5, 4, 2]
    S = X[:, cols]
    u = np.zeros(len(A))
    # Intercept and level 2 overflow. The two level-2 slopes cancel in x.
    u[[2, 6]] = np.finfo(float).max
    u[[1, 3]] = [7., -3.]
    assert np.isposinf((X.T @ u)[3])
    assert_array_equal(S.T @ u, exact_score(A[:, cols], u))
    for value in (np.inf, -np.inf, np.nan):
        u.fill(0)
        u[1] = value
        # Indicator and slope of level 3 must multiply their implicit zero.
        with np.errstate(invalid="ignore"):
            assert_array_equal(S.T @ u, A[1, cols] * value)


def test_borrowed_slope_reads_changes_after_full_score():
    f = np.arange(160) % 3
    x = np.ones(len(f))
    X = XtX.from_blocks([dict(names=["x"], values=[x]),
                         dict(names=["a", "b", "c"], values=[x], codes=f)], n=len(f))
    u = np.arange(len(f), dtype=float) - 2
    S = X[:, [3, 0, 3, 1]]
    assert_array_equal(X.T @ u, np.column_stack((x, np.eye(3)[f])).T @ u)
    for value in (-7., np.inf, 2.):
        x[0] = value
        with np.errstate(invalid="ignore"):
            A = np.column_stack((x, x[:, None] * np.eye(3)[f]))
            assert_array_equal(S.T @ u, (A[:, [3, 0, 3, 1]] * u[:, None]).sum(axis=0))


def test_full_validation_does_not_change_score_rounding():
    f = pd.Categorical(np.arange(8) // 4)
    X = design_matrix("~ 0 + x + f", pd.DataFrame(dict(x=np.ones(8), f=f)))
    u = np.array([1., 2.**-53, 2.**-106, 0., 0., 0., 2.**-107, 0.])
    # Include both the numeric column and one level, whatever their order.
    S = X[:, [0, 2]]
    cold = S.T @ u
    assert np.max(cold) <= 1. + np.finfo(float).eps
    assert np.max(cold) >= 1.
    X.T @ np.ones(8)
    assert_array_equal(S.T @ u, cold)


def test_score_of_a_projection_computes_the_shared_products_first():
    # The product a:b has no values in place. The projection of a row needs it before the score does.
    n = 4096
    d = pd.DataFrame(dict(a=np.full(n, 2.), b=1. + np.arange(n)))
    X = design_matrix("~ 0 + a:b", d)
    A = (d.a * d.b).to_numpy()[:, None]
    b = np.ones(1)

    def score(X, b):
        return {"s": X.T @ (X @ b)}

    alone = XtX.design_prepare(score, X, coefficients="b")
    assert_array_equal(alone(b=b)["s"], A.T @ (A @ b))
