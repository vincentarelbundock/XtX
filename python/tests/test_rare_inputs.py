"""Rare inputs of the C core: each test fails when the check named above it is taken out."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix
from XtX import _core


def same(a, b, rtol=1e-10):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=rtol, atol=1e-300, equal_nan=True)


# range_scan() reads four values at a time, in two SSE lanes
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_non_finite_value_at_every_position(bad):
    n = 13  # three groups of four and a remainder
    g = pd.Categorical(list("abc" * 5)[:n])
    for i in range(n):
        x = np.arange(1.0, n + 1)
        x[i] = bad
        D = design_matrix("~ g + x", pd.DataFrame({"g": g, "x": x}))
        X = np.asarray(D)
        with np.errstate(invalid="ignore"):
            same(D.T @ D, X.T @ X)  # 0 * inf is nan in the columns of g
            same(D @ np.r_[0.0, 0, 0, 1], X @ np.r_[0.0, 0, 0, 1])
            same(D.T @ np.r_[np.zeros(n - 1), 1.0], X.T @ np.r_[np.zeros(n - 1), 1.0])


# the running products of factor_entries() and entries_range() stay within a bound
def test_zeros_of_a_factor_meet_a_product_that_overflows():
    d = pd.DataFrame({"x": [1e200, 1.0, 2.0, 1e200], "z": [1e200, 3.0, 4.0, 1.0], "f": pd.Categorical(list("abca")),
                      "g": pd.Categorical(list("uvuv"))})
    for fo in ("~ 0 + f:x:z", "~ 0 + x:z:f", "~ 0 + x:f:z", "~ 0 + x:z:f:g", "~ 0 + f:x:g:z"):
        with np.errstate(invalid="ignore", over="ignore"):
            D = design_matrix(fo, d)
            X = np.asarray(D)
            same(D.to_sparse().toarray(), X)
            same(D @ np.ones(D.p), X @ np.ones(D.p))
            same(D.T @ D, X.T @ X)


@pytest.mark.parametrize("n", [2047, 2048, 2049, 4097])
def test_narrow_interaction_panel(n):
    rng = np.random.default_rng(19)
    data = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    # Force the ordered fallback after a complete panel has been written.
    data.loc[n - 1, ["a", "b"]] = 1e65
    design = design_matrix("~ a * b + c", data)
    cols = [design.p - 1, 1, 0]
    x = np.asarray(design)[:, cols]
    v = np.diag([0.5, 2., 3.])
    same(XtX._design.quadratic_diagonal(design[:, cols], v), ((x @ v) * x).sum(1))


# selected_row() finds every request of a column, and the panel of products is checked
def test_quadratic_form_of_many_selected_products():
    rng = np.random.default_rng(8)
    n = 3000
    d = pd.DataFrame(rng.normal(size=(n, 7)), columns=list("abcdefg"))
    D = design_matrix("~ (a + b + c + d + e + f + g)**3", d)
    X = np.asarray(D)
    cols = np.r_[rng.permutation(D.p)[:40]]  # 32 columns and more, not all of them variables
    A = rng.normal(size=(40, 40))
    V = A @ A.T / 40
    same(XtX._design.quadratic_diagonal(D[:, cols], V), ((X[:, cols] @ V) * X[:, cols]).sum(1))
    # a row whose fourth-order products overflow, next to rows that do not
    d.loc[[3, 40], ["a", "b", "c"]] = 1e70
    D = design_matrix("~ (a + b + c + d + e + f + g)**3", d)
    X = np.asarray(D)
    with np.errstate(over="ignore", invalid="ignore"):
        want = ((X[:, cols] @ V) * X[:, cols]).sum(1)
        got = XtX._design.quadratic_diagonal(D[:, cols], V)
    ok = np.isfinite(want)
    assert ok.sum() == n - 2
    same(got[ok], want[ok])


# a shift that restores the columns only to 1e-6 is refused
def test_center_check_is_relative_to_rounding():
    T = np.array([[1.0, 5.0], [0.0, 1.0]])
    X = np.array([[1.0, 2.0], [1.0, 3.0], [1.0, 7.0]])
    assert _core.center_check(np.asfortranarray(X), X.copy(order="F"), np.asfortranarray(T)) is not None
    assert _core.center_check(np.asfortranarray(X + 1e-6), np.asfortranarray(X), np.asfortranarray(T)) is None


def logit(D, y, b):
    """Value, gradient and Hessian in one pass over tiles of rows."""
    with XtX.design_fuse() as out:
        eta = D @ out.input(b)
        p = 1 / (1 + np.exp(-eta))
        out.output(value=(np.log1p(np.exp(eta)) - y * eta).sum(), gradient=D.T @ (p - y), hessian=D.crossprod(weights=p * (1 - p)))
    return out


# contrasts of one entry per level that is not 1; x:g next to f and x:f with another coding
@pytest.mark.parametrize("formula", [
    "~ x + C(f, contr.custom([[0, 0, 0], [2, 0, 0], [0, -1, 0], [0, 0, 3]]))",
    "~ f + x + x:g",
    "~ g + x + x:f",
    "~ f + x + x:C(f, contr.treatment(base='c'))",
    "~ f + z + x:f",
])
def test_objective_of_related_factors(formula):
    rng = np.random.default_rng(12)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "f": pd.Categorical(rng.choice(list("abcd"), n)),
                      "g": pd.Categorical(rng.choice(list("abcd"), n))})
    D = design_matrix(formula, d)
    X, b, y = np.asarray(D), rng.normal(size=D.p) / 5, rng.integers(0, 2, n).astype(float)
    p = 1 / (1 + np.exp(-(X @ b)))
    out = logit(D, y, b)
    same(D @ b, X @ b)
    same(D.T @ (D @ b), X.T @ (X @ b))
    same(out["gradient"], X.T @ (p - y), 1e-9)
    same(out["hessian"], X.T @ ((p * (1 - p))[:, None] * X), 1e-9)


# range_scan() reads chunks of 4096 values and keeps the extremes of all of them
@pytest.mark.parametrize("row", [0, 4095, 4096, 8191, 8192, 8199])
def test_extreme_values_anywhere_in_a_long_variable(row):
    n = 8200
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"x": rng.uniform(1, 2, n), "g": pd.Categorical(np.arange(n) % 3)})
    w = rng.uniform(1, 2, n)
    for x, wi, others in ((1e200, 0.0, 1.0), (1e-170, 1e45, 0.0)):  # (w x) x is a number, w x^2 is nan or loses it
        d["x"] = others * d["x"]
        d.loc[row, "x"], w[row] = x, wi
        D = design_matrix("~ g + x", d)
        X = np.asarray(D)
        want = (X * w[:, None]).T @ X
        assert np.isfinite(want).all() and want[3, 3] > 0
        same(D.crossprod(weights=w), want)
        same(XtX._diagonals.gram_diagonal(D, weights=w), np.diag(want))


# exceptional_entry(): w x alone is too small for a double, w x z is not
@pytest.mark.parametrize("formula", ["~ 0 + x + z", "~ 0 + z + x"])
def test_weighted_product_of_tiny_and_large_columns(formula):
    d = pd.DataFrame({"x": [1e250, 1.0], "z": [1e-250, 1.0]})
    D = design_matrix(formula, d)
    w = np.array([1e-90, 0.0])
    i, j = list(D.columns).index("x"), list(D.columns).index("z")
    for G in (D.crossprod(weights=w), D[:, [0, 1]].crossprod(weights=w)):
        np.testing.assert_allclose([G[i, j], G[j, i]], 1e-90)


# a cell where a variable is all but constant: gram_operator() has no accurate factor, and uses the diagonal
def test_cell_factor_refuses_a_small_pivot():
    def solves(d):
        x = np.r_[np.tile([-1.0, 1.0], 6), 1 + np.sqrt(d) * np.tile([-1.0, 1.0], 6)]
        D = design_matrix("~ x * g", pd.DataFrame({"x": x, "g": np.repeat(["a", "b"], 12)}))
        A = XtX.gram_operator(D)
        assert A.cells == 2
        return np.allclose(A.precondition(A.mult(np.arange(1.0, 5))), np.arange(1.0, 5), rtol=1e-6)

    assert solves(1e-3)
    assert not solves(1e-10)

    # a variable that is all but constant within each level
    def within(e):
        z = np.repeat([0.0, 1.0, 5.0], 8) + e * np.tile([-1.0, 1.0], 12)
        D = design_matrix("~ g + z", pd.DataFrame({"z": z, "g": np.repeat(["a", "b", "c"], 8)}))
        A = XtX.gram_operator(D)
        assert A.cells == 3
        return np.allclose(A.precondition(A.mult(np.arange(1.0, 5))), np.arange(1.0, 5), rtol=1e-3)

    assert within(1e-2)
    assert not within(1e-5)


# a coefficient or a response that is not finite meets the zeros of the design, wherever it is
@pytest.mark.parametrize("formula", ["~ x + f", "~ x * f + g", "~ 0 + f:g"])
def test_non_finite_operand_at_every_position(formula):
    d = pd.DataFrame({"x": np.arange(1.0, 13), "f": pd.Categorical(list("abc") * 4), "g": pd.Categorical(["u", "v"] * 6)})
    D = design_matrix(formula, d)
    X = np.asarray(D)
    with np.errstate(invalid="ignore"):
        for j in range(D.p):
            b = np.ones(D.p)
            b[j] = np.inf
            same(D @ b, X @ b)
            same(D @ np.c_[np.ones(D.p), b], X @ np.c_[np.ones(D.p), b])
        for i in range(12):
            y = np.ones(12)
            y[i] = np.inf
            same(D.T @ y, X.T @ y)
            same(D.crossprod(weights=y), X.T @ (y[:, None] * X))


# a missing value among the values that are coded by hashing
@pytest.mark.parametrize("at", [0, 7, 499])
def test_missing_value_among_real_groups(at):
    rng = np.random.default_rng(1)
    D = design_matrix("~ x", pd.DataFrame({"x": rng.normal(size=500)}))
    by = rng.normal(size=500)
    by[at] = np.nan
    with pytest.raises(ValueError, match="missing"):
        XtX.design_statistic(D, "sum", by=by)


# sums by group when the last block holds one row
@pytest.mark.parametrize("n", [2047, 2048, 2049, 4097])
def test_group_sums_at_the_edge_of_a_block(n):
    rng = np.random.default_rng(n)
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "f": pd.Categorical(rng.choice(list("abc"), n))})
    D = design_matrix("~ x * f + x:z", d)
    by = rng.integers(0, 4, n)
    X, w = np.asarray(D), rng.uniform(size=n)
    for v in (None, w):
        W = X if v is None else X * v[:, None]
        got = XtX.design_statistic(D, "sum", by=by, weights=v)
        np.testing.assert_allclose(np.asarray(got), [W[by == g].sum(0) for g in range(4)], atol=1e-10)


# the sums of each thread start at zero, in memory that was used before
def test_repeated_group_sums_on_several_threads():
    rng = np.random.default_rng(4)
    n = 400_000
    codes = rng.integers(1, 50, size=n, dtype=np.int32)
    x = np.asfortranarray(rng.normal(size=(n, 2)))
    ref = np.column_stack([np.bincount(codes - 1, x[:, j], 49) for j in range(2)])
    for _ in range(4):
        np.testing.assert_allclose(_core.group_sum(codes, 49, x, 4), ref, atol=1e-8)


# the shift of a variable is its mean only when the mean is larger than the standard deviation
@pytest.mark.parametrize("n", [3, 5, 7, 8])
def test_center_shift(n):
    x = np.arange(n) - n / 2 + 0.1
    for c in (0.0, 1.0, 3.0, 100.0):
        v = x + c
        expected = v.mean() if abs(v.mean()) > v.std(ddof=1) else 0.0
        np.testing.assert_allclose(_core.center_shift(v), expected, atol=1e-12)
