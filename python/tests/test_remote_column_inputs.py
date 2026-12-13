"""A lazy column of a remote design as weights, response, `by` or z (XtX._remote, _remote_source)."""

import numpy as np
import pytest

import XtX
from test_remote import _frame, _load, _same

duckdb = pytest.importorskip("duckdb")

FORMULAS = ["y ~ x + z", "y ~ f * x", "y ~ f + h + x", "y ~ f:h + x", "y ~ C(k) + x + lg", "y ~ f + k + h"]


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _pair(con, formula, compress, na=False):
    df = _load(con, _frame(na=na))
    D = XtX.design_matrix(formula, con, table="d", compress=compress)
    E = XtX.design_matrix(formula, df)
    b = np.random.default_rng(7).normal(size=D.p) * 0.3
    return D, E, b


def _weights(D, E, b):
    """Huber-style weights min(1, 1 / |r|) from the residuals, as a lazy column and as an array."""
    r = D.column("y") - D @ b
    w = 1.0 / (1.0 + abs(r))
    re = E.column("y") - E @ b
    return w, 1.0 / (1.0 + np.abs(re)), r, re


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("formula", FORMULAS)
def test_weights_and_responses(con, formula, compress):
    D, E, b = _pair(con, formula, compress)
    w, we, r, re = _weights(D, E, b)
    _same(D.crossprod(weights=w), E.crossprod(weights=we))
    if compress and formula == "y ~ f + k + h":
        assert D._paths == (0, 0)  # (the compressed scan ran, with the column as the weights)
    _same(D.T @ (w * D.column("y")), E.T @ (we * E.column("y")))
    _same(D.T @ r, E.T @ re)
    _same(D.T @ [r, D.column("y")], E.T @ np.column_stack([re, E.column("y")]))
    _same(D.T @ (D @ np.column_stack([b, 2 * b])), E.T @ (E @ np.column_stack([b, 2 * b])))
    _same(D.sum(weights=w), E.sum(weights=we))
    _same(D.mean(weights=w), E.sum(weights=we) / we.sum())
    s = XtX.design_statistic(D, "mean", weights=w)
    _same(s.to_numpy(), XtX.design_statistic(E, "mean", weights=we).to_numpy())


@pytest.mark.parametrize("compress", [False, True])
def test_by_and_moments(con, compress):
    D, E, b = _pair(con, "y ~ f + x", compress)
    w, we, r, re = _weights(D, E, b)
    g = D.column("g") + 1
    got = XtX.design_statistic(D, "sum", by=g, weights=w)
    ref = XtX.design_statistic(E, "sum", by=E.column("g") + 1, weights=we)
    _same(got.sort_index().to_numpy(), ref.sort_index().to_numpy())
    m = XtX.augmented_gram(D, r, weights=w)
    me = XtX.augmented_gram(E, re, weights=we)
    for k in ("xtx", "xty", "yty", "tss", "sumy", "n", "sumw"):
        if k in me:
            _same(m[k], me[k])
    m = XtX.augmented_gram(D, "y", weights=w, centered=False)
    _same(m["xty"], XtX.augmented_gram(E, E.column("y"), weights=we, centered=False)["xty"])


@pytest.mark.parametrize("compress", [False, True])
def test_missing_values(con, compress):
    D, E, b = _pair(con, "y ~ f + x", compress, na=True)
    w, we, r, re = _weights(D, E, b)
    _same(D.crossprod(weights=w), E.crossprod(weights=we))
    _same(D.T @ (w * D.column("y")), E.T @ (we * E.column("y")))


@pytest.mark.parametrize("compress", [False, True])
def test_huber_irls(con, compress):
    """Three iterations of Huber-weighted least squares: the same on DuckDB and in memory."""
    D, E, _ = _pair(con, "y ~ f * x + lg", compress)
    b = np.linalg.lstsq(E.crossprod(), E.T @ E.column("y"), rcond=None)[0]
    be = b.copy()
    k = 0.5
    for _ in range(3):
        r = D.column("y") - D @ b
        w = 1.0 / (1.0 + abs(r) / k)  # smooth Huber-like weights, expressed in arithmetic
        b = np.linalg.solve(D.crossprod(weights=w), D.T @ (w * D.column("y")))
        re = E.column("y") - E @ be
        we = 1.0 / (1.0 + np.abs(re) / k)
        be = np.linalg.solve(E.crossprod(weights=we), E.T @ (we * E.column("y")))
    _same(b, be)


def test_computed_columns_and_levels(con):
    """compute() columns, and a factor predictor (its joins) as a weight."""
    D, E, b = _pair(con, "y ~ f * h + x", False)
    r = (D.column("y") - D @ b).compute()
    re = E.column("y") - E @ b
    w = 1.0 / (1.0 + r * r)
    _same(D.crossprod(weights=w), E.crossprod(weights=1.0 / (1.0 + re * re)))


def test_other_design_and_shapes(con):
    D, E, b = _pair(con, "y ~ x", False)
    D2 = XtX.design_matrix("y ~ x", con, table="d")
    other = D2.column("w")
    for call in (lambda: D.crossprod(weights=other), lambda: D.T @ other, lambda: D.sum(weights=other),
                 lambda: XtX.augmented_gram(D, "y", weights=other), lambda: XtX.design_statistic(D, "sum", by=other)):
        with pytest.raises(ValueError, match="another remote design"):
            call()
    with pytest.raises(ValueError, match="one column"):
        D.crossprod(weights=D @ np.ones((D.p, 2)))
    with pytest.raises(TypeError):
        D.crossprod(weights=np.ones(D.n))
