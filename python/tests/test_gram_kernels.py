"""X'X and X'y where the core chooses another loop: rows sorted by the factors, terms with a single column (two levels)
in the dense part, few dense columns in place (as r/inst/tinytest/test_gram_kernels.R)."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

FORMULAS = ["~ x + f", "~ x * f", "~ f * g", "~ 0 + f:x + z", "~ x + z + f + g", "~ a + b + c + e",
            "~ a * b * c * e", "~ x * (a + b + c + e) + f", "~ x:a + z:b + c + e + u + a:b",
            "~ C(a, contr.sum) + C(b, contr.sum) + c + e + u + x", "~ 0 + x + z + I(x**2) + I(z**2) + x:z",
            "~ poly(x, 5) * poly(z, 4)", "~ poly(x, 6) * poly(z, 5)"]


def frame(n, seed):
    r = np.random.default_rng(seed)
    d = {"x": r.normal(size=n), "z": r.normal(size=n), "u": r.random(n) > 0.3,
         "f": pd.Categorical(r.integers(0, 6, n), categories=range(6)),
         "g": pd.Categorical(r.integers(0, 4, n), categories=range(4))}
    d |= {k: pd.Categorical(r.integers(0, 2, n), categories=range(2)) for k in "abce"}
    return pd.DataFrame(d)


def near(got, a, b, w=None):
    b = b if w is None else w.reshape(-1, 1) * b
    assert np.max(np.abs(got - a.T @ b) / (np.abs(a).T @ np.abs(b) + 1e-300)) < 1e-14


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("order", [None, ["f", "g"], ["a", "b", "c", "e", "f"]])
def test_gram_and_xty(formula, order):
    for n in (300, 2048, 5000):
        d = frame(n, n)
        if order:
            d = d.sort_values(order, ignore_index=True)
        w = np.random.default_rng(n).normal(size=n)
        D = design_matrix(formula, d)
        X, Y = np.asarray(D), np.column_stack([w, d.x, d.z])
        for G, v in ((D.crossprod(), None), (D.crossprod(weights=w), w)):
            np.testing.assert_array_equal(G, G.T)
            near(G, X, X, v)
        near(D.T @ w[:, None], X, w[:, None])
        near(D.T @ Y, X, Y)
        near(D.sum(axis=0)[:, None], X, np.ones((n, 1)))


def test_counts_are_exact():
    d = frame(40_000, 1)
    D = design_matrix("~ a + b + c + e + u + f", d)
    X = np.asarray(D)
    np.testing.assert_array_equal(D.crossprod(), X.T @ X)
