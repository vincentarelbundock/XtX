"""The operands of designs: real numbers in the right shape, or an error that says what is wrong."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from _frames import design_matrix

import XtX

N = 6
X = np.column_stack([np.ones(N), [1.0, 2.0, 4.0, 3.0, 5.0, 7.0], np.arange(N) % 2])
D = XtX.from_blocks([dict(names=["1"]), dict(names=["x"], values=[X[:, 1]]),
                     dict(names=["b"], positions=[1], codes=np.arange(N) % 2)], n=N)
DESIGNS = {"design": (D, X), "dense": (XtX.from_array(X), X), "scaled": (2 * D, 2 * X),
           "columns": (D[:, [2, 1]], X[:, [2, 1]]), "combination": (D - 3 * D, -2 * X)}
MATRICES = DESIGNS | {f"{k}.T": (x.T, M.T) for k, (x, M) in DESIGNS.items()}


@pytest.fixture(params=MATRICES)
def pair(request):
    return MATRICES[request.param]


def bad_vectors(n):
    dates = np.datetime64("2020-01-01") + np.arange(n)
    return [np.ones(n) * 1j, np.array(["1"] * n), np.array(["1"] * n, dtype=object), pd.Series(["1"] * n), dates,
            np.where(np.arange(n) == 1, np.datetime64("NaT", "D"), dates), np.arange(n) * np.timedelta64(1, "D"),
            pd.Series(dates).dt.tz_localize("UTC"), [1j] * n]


def test_products_need_real_numbers(pair):
    x, M = pair
    n, p = M.shape
    for left, right in zip(bad_vectors(n), bad_vectors(p)):
        for f in (lambda: x @ right, lambda: np.asarray(left) @ x, lambda: x * right if x.shape[1] == n else x.T * right):
            with pytest.raises(ValueError, match="real numbers"):
                f()
    with pytest.raises(ValueError, match="real numbers, not csr_array"):
        x @ sp.csr_array(np.eye(p))
    np.testing.assert_allclose(sp.csr_array(np.eye(n)) @ x, M)


def test_other_operands_need_real_numbers():
    g = XtX.design_groups(D, np.arange(N) % 3)
    V = np.eye(3)
    for bad in bad_vectors(N):
        for f in (lambda: D * bad, lambda: D / bad, lambda: D.T * bad, lambda: D.crossprod(weights=bad), lambda: D.sum(weights=bad),
                  lambda: XtX._diagonals.gram_diagonal(D, weights=bad),
                  lambda: XtX.gram_operator(D, weights=bad), lambda: XtX.gram_operator(D, rhs=bad), lambda: XtX.qr(D).coef(bad),
                  lambda: XtX.design_statistic(D, "sum", weights=bad), lambda: g.T @ bad, lambda: g.__rmul__(bad),
                  lambda: g @ bad[:3], lambda: XtX.from_array(np.reshape(bad, (N, 1))),
                  lambda: XtX._design.quadratic_diagonal(D, np.reshape(bad[:1], (1, 1)))):
            with pytest.raises(ValueError, match="real numbers"):
                f()
    with pytest.raises(ValueError, match="real numbers"):
        XtX._design.quadratic_diagonal(D, V * 1j)


def test_shapes_of_operands(pair):
    x, M = pair
    n, p = M.shape
    for bad in (2.0, np.ones(p + 1), np.ones((2, p, 3))):
        with pytest.raises(ValueError):
            x @ bad
    for bad in (2.0, np.ones(n + 1), np.ones((2, 3, n))):
        with pytest.raises(ValueError, match="matmul"):
            bad @ x


@pytest.mark.parametrize("weights", [np.ones((2, 3)), np.ones((3, 2)), np.ones((1, 6)), np.ones(5), np.array(2.0)])
def test_weights_are_one_number_per_row(weights):
    for f in (D.crossprod, D.sum, D.mean, lambda weights: XtX._diagonals.gram_diagonal(D, weights=weights),
              lambda weights: XtX.design_statistic(D, "sum", weights=weights)):
        with pytest.raises(ValueError, match="weights"):
            f(weights=weights)


def test_accepted_operands():
    w = np.arange(1.0, N + 1)
    want = X.T @ (w[:, None] * X)
    for ok in (w, w[:, None], w.astype(int), w.tolist(), pd.Series(w), pd.DataFrame({"w": w}), pd.Series(w, dtype="Int64"),
               np.array([Decimal(int(v)) for v in w])):
        np.testing.assert_allclose(D.crossprod(weights=ok), want)
    np.testing.assert_allclose(D @ np.array([True, False, True]), X @ [1, 0, 1])
    assert np.isnan(D @ np.array([1.0, None, 2.0], dtype=object)).all()


def test_masked_values_are_missing():
    y = np.ma.array(np.arange(6), mask=[False, True, False, False, False, False])
    assert np.isnan(D.T @ y).any() and np.isnan(D.sum(weights=y)).any() and np.isnan(np.asarray(y * D)[1]).all()
    assert np.isnan(XtX.from_array(np.ma.column_stack([y, y])).sum()).all()
    np.testing.assert_array_equal(D.T @ np.ma.array(X[:, 1], mask=False), X.T @ X[:, 1])


@pytest.mark.parametrize("name", DESIGNS)
def test_series_on_the_left(name):
    x, M = DESIGNS[name]
    w = pd.Series(np.arange(1.0, N + 1))
    for s in (w, np.sqrt(w), pd.DataFrame({"w": w})):
        got = s * x
        assert type(got) is type(x)
        np.testing.assert_allclose(np.asarray(got), s.to_numpy().reshape(-1, 1) * M)
    np.testing.assert_allclose(np.asarray(w * x.T), M.T * w.to_numpy())
    g, h = XtX.design_groups(D, np.arange(N) % 3), XtX.design_groups(D, np.arange(N) % 2)
    np.testing.assert_allclose((g.T @ (w * h)).toarray(), (g.T @ (w.to_numpy() * h)).toarray())


def test_elementwise_functions_need_the_dense_matrix(pair):
    x, M = pair
    with pytest.raises(TypeError, match="ufunc"):
        np.exp(x)
    with pytest.raises(TypeError):
        M / x


def test_variables_of_a_formula_are_real_numbers():
    d = pd.DataFrame({"x": np.arange(4.0), "z": np.arange(4) * 1j,
                      "when": pd.to_datetime(["2020-01-01", "2020-01-02", None, "2020-01-05"])})
    for formula in ("~ z", "~ x:z", "~ I(x * 1j)", "~ when"):
        with pytest.raises(ValueError, match="real numbers"):
            design_matrix(formula, d)
