"""Products of numeric variables (x:y, poly(x, 2):f) are computed a block of rows at a time, for BLAS or beside the
codes of factors. They have the values of the dense columns, and the same accuracy as a matrix. See
r/inst/tinytest/test_numeric_products.R."""

import numpy as np
import pytest
from _roundoff import assert_within_roundoff

import XtX

pd = pytest.importorskip("pandas")
formulaic = pytest.importorskip("formulaic")

N = 20011
FORMULAS = [
    "x * y",
    "0 + x:y",
    "x * y * z * u",
    "poly(x, 2):poly(y, 2):z",
    "poly(x, 2):y:z",
    "y:poly(x, 2):z:u",
    "x * y + f",
    "x:y:f",
    "0 + x:y + f",
    "y:f:z:g",
    "x * y * f * g",
    "poly(x, 2) * f",
    "f * poly(x, 2)",
    "poly(x, 2):f:g",
    "f:g:poly(x, 2)",
    "f:poly(x, 2):g",
    "x:y:C(f, contr.sum)",
    "poly(x, 2):C(f, contr.sum)",
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(41)
    return pd.DataFrame(
        {
            "x": rng.normal(size=N),
            "y": rng.normal(size=N),
            "z": rng.exponential(size=N),
            "u": rng.uniform(size=N),
            "f": pd.Categorical(np.array(list("abcd"))[np.arange(N) % 4]),
            "g": pd.Categorical(np.array(list("pqrstuv"))[np.arange(N) // 3 % 7]),
        }
    )


@pytest.fixture(params=[1, 3])
def threads(request):
    old = XtX.options(threads=request.param)
    yield request.param
    XtX.options(**old)


def both(formula, data):
    dense = formulaic.model_matrix(formula, data).to_numpy(dtype=float)
    return formulaic.model_matrix(formula, data, materializer=XtX.FormulaicMaterializer), dense


@pytest.mark.parametrize("formula", FORMULAS)
def test_products_match_the_dense_columns(formula, data, threads):
    D, M = both(formula, data)
    rng = np.random.default_rng(5)
    w, s, Y = rng.uniform(size=N), rng.normal(size=N), rng.normal(size=(N, 3))
    B = rng.normal(size=(M.shape[1], 3))
    A = abs(M)
    assert_within_roundoff(D.crossprod(), M.T @ M, A.T @ A, N)
    np.testing.assert_array_equal(D.crossprod(), D.crossprod())
    for v in (w, s):
        assert_within_roundoff(D.crossprod(weights=v), M.T @ (v[:, None] * M), A.T @ (abs(v)[:, None] * A), N)
    assert_within_roundoff(D.T @ Y, M.T @ Y, A.T @ abs(Y), N)
    assert_within_roundoff(D.T @ s, M.T @ s, A.T @ abs(s), N)
    assert_within_roundoff(D @ B, M @ B, A @ abs(B), M.shape[1])
    assert_within_roundoff(D @ B[:, 0], M @ B[:, 0], A @ abs(B[:, 0]), M.shape[1])
    # A unit vector selects a column: its entries have the rounding of formulaic.
    unit = np.eye(M.shape[1])
    np.testing.assert_array_equal(D @ unit, M)
    np.testing.assert_array_equal(D @ unit[:, -1], M[:, -1])


@pytest.mark.parametrize("formula", ["x:y", "x:y + f"])
def test_cancellation_across_blocks(formula, data, threads):
    far = [0, N // 2, N - 1]
    d = data.assign(x=0.0, y=0.0)
    d.loc[far, "x"] = [2.0**30, 1, 2.0**30]
    d.loc[far, "y"] = [2.0**30, 1, -(2.0**30)]
    D, M = both(formula, d)
    at = M.shape[1] - 1
    assert abs(M[:, at]).sum() == 2.0**61 + 1
    assert D.crossprod()[0, at] == 1
    np.testing.assert_array_equal((D.T @ np.column_stack([np.ones(N), np.full(N, 2.0)]))[at], [1, 2])


@pytest.mark.parametrize("formula", ["x * y", "x * y + f", "x:y:f"])
def test_infinite_products_multiply_zeros(formula, data, threads):
    d = data.copy()
    d.loc[:2, ["x", "y"]] = 1e200
    with np.errstate(all="ignore"):
        D, M = both(formula, d)
        want = M.T @ M
    got = D.crossprod()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isposinf(got), np.isposinf(want))
