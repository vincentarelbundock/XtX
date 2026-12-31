"""Use the same model code on dense arrays, in-memory designs and DuckDB."""
import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix
from scipy.interpolate import BSpline
from scipy.special import expit
from scipy.stats import norm

import XtX
from _frames import design_matrix, duckdb


def ridge_path(X, y, lambdas, logistic=False):
    G = X.T @ X
    r = X.T @ y
    P = np.eye(X.shape[1])
    P[0, 0] = 0
    if not logistic:
        return np.stack([np.linalg.solve(G + lam * P, r) for lam in lambdas])
    path = []
    for lam in lambdas:
        # At b = 0, p = 1/2. Reuse the intercept column of G for X'1.
        b = np.linalg.solve(G / 4 + lam * P, r - G[:, 0] / 2)
        for _ in range(6):
            m = expit(X @ b)
            w = m * (1 - m)
            H = X.T @ (w[:, None] * X)
            b = np.linalg.solve(H + lam * P, r - X.T @ m + H @ b)
        path.append(b)
    return np.stack(path)


def location_scale(X1, X2, y, b):
    j = X1.shape[1]
    e = y - X1 @ b[:j]
    s = X2 @ b[j:]
    q = np.exp(-2 * s)
    u1 = e * q
    u2 = e * u1 - 1
    w = -2 * u1
    H11 = X1.T @ ((-q)[:, None] * X1)
    H12 = X1.T @ (w[:, None] * X2)
    H22 = X2.T @ ((-2 * e * u1)[:, None] * X2)
    return dict(value=(-s - (np.log(2 * np.pi) + e * u1) / 2).sum(),
                score=np.concatenate([X1.T @ u1, X2.T @ u2]),
                H=np.block([[H11, H12], [H12.T, H22]]))


def spline_path(X, y, S, lambdas):
    G = X.T @ X
    r = X.T @ y
    path = []
    for lam in lambdas:
        A = G + lam * S
        path.append((np.linalg.solve(A, r), np.trace(np.linalg.solve(A, G))))
    return path


@pytest.fixture(scope="module")
def models():
    old = XtX.options(threads=1)
    rng = np.random.default_rng(197)
    n = 96
    d = pd.DataFrame(dict(x=rng.uniform(-1, 1, n), z=rng.normal(size=n), f=list("abc") * (n // 3),
                          y=rng.normal(size=n), hit=rng.binomial(1, .4, n)))
    # Materialise the basis once, before loading the table.
    knots = [-1] * 4 + [-.3, .3] + [1] * 4
    d[[f"b{i}" for i in range(1, 6)]] = BSpline.design_matrix(d.x, knots, 3).toarray()[:, 1:]
    try:
        with duckdb.connect(config={"threads": 1}) as con:
            con.execute("create table models as select * from d")
            yield d, con
    finally:
        XtX.options(**old)


def designs(models, formula):
    d, con = models
    design = design_matrix(formula, d)
    remote = design_matrix(formula, con, table="models")
    return np.asarray(model_matrix(formula, d), dtype=float), design, remote


def check(got, expected):
    assert np.shape(got) == np.shape(expected)
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=1e-9)


LAMBDAS = (.05, .6, 4)


@pytest.mark.parametrize("logistic", [False, True])
def test_ridge(models, logistic):
    A, X, D = designs(models, "~ x + z + f")
    response = "hit" if logistic else "y"
    y = models[0][response].to_numpy()
    expected = ridge_path(A, y, LAMBDAS, logistic)
    check(ridge_path(X, y, LAMBDAS, logistic), expected)
    check(ridge_path(D, D.column(response), LAMBDAS, logistic), expected)
    for lam, b in zip(LAMBDAS, expected):
        eta = A @ b
        e = y - (expit(eta) if logistic else eta)
        check(A.T @ e, lam * np.r_[0, b[1:]])


def test_location_scale(models):
    A, X, D = designs(models, "~ x + z + f")
    y = models[0].y.to_numpy()
    beta = np.array([.2, -.1, .15, -.2, -.1, .1])
    # Distinct designs over the same rows. Only the intercept is shared.
    i, j = [0, 1, 3, 4], [0, 2]
    X1, X2 = A[:, i], A[:, j]
    expected = location_scale(X1, X2, y, beta)
    for design, response in ((X, y), (D, D.column("y"))):
        got = location_scale(design[:, i], design[:, j], response, beta)
        for key in expected:
            check(got[key], expected[key])

    # Central differences of an independent scalar log likelihood.
    def ll(b):
        return norm.logpdf(y, X1 @ b[:4], np.exp(X2 @ b[4:])).sum()

    check(expected["value"], ll(beta))
    e = y - X1 @ beta[:4]
    assert e.min() < 0 < e.max()  # the mixed block has weights of both signs
    h = 5e-5
    steps = np.eye(len(beta)) * h
    for k, u in enumerate(steps):
        a, b = beta + u, beta - u
        g = (ll(a) - ll(b)) / (2 * h)
        assert abs(expected["score"][k] - g) < 1e-5
        for col, v in enumerate(steps):
            H = (ll(a + v) - ll(a - v) - ll(b + v) + ll(b - v)) / (4 * h**2)
            assert abs(expected["H"][k, col] - H) < 5e-5


def test_spline(models):
    A, X, D = designs(models, "~ b1 + b2 + b3 + b4 + b5 + f")
    y = models[0].y.to_numpy()
    S = np.zeros((A.shape[1], A.shape[1]))
    # Second differences couple adjacent coefficients. Leave the factor alone.
    L = np.diff(np.eye(6), n=2, axis=0)[:, 1:]
    S[1:6, 1:6] = L.T @ L
    expected = spline_path(A, y, S, LAMBDAS)
    for design, response in ((X, y), (D, D.column("y"))):
        got = spline_path(design, response, S, LAMBDAS)
        assert len(got) == len(LAMBDAS)
        for (b, edf), (b_ref, edf_ref) in zip(got, expected):
            check(b, b_ref)
            check(edf, edf_ref)
    for lam, (b, edf) in zip(LAMBDAS, expected):
        check(A.T @ (y - A @ b), lam * S @ b)
        check(edf, np.trace(A @ np.linalg.solve(A.T @ A + lam * S, A.T)))
