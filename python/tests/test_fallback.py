"""The row-entry kernels behind the products of designs the structured
kernels decline: results equal the products of the dense matrix, with its
NaN and Inf semantics."""

import warnings

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, moments
from _sums import assert_sums
from XtX import quadratic_diagonal


def make(n=400, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.normal(size=n),
        "z": rng.normal(size=n),
        "g": pd.Categorical(rng.choice(list("abcd"), n)),
        "h": pd.Categorical(rng.choice(list("uvw"), n)),
        "w": rng.uniform(0.5, 2, n),
    })


def with_inf(d):
    d = d.copy()
    d.loc[3, "x"] = np.inf
    d.loc[7, "z"] = -np.inf
    d.loc[9, "x"] = np.nan
    return d


def with_huge(d):
    d = d.copy()
    d.loc[5, "x"] = 1e160
    d.loc[6, "z"] = 1e160
    return d


CASES = [
    ("y ~ g * x + z", with_inf),
    ("y ~ g:x + h * z", with_inf),
    ("y ~ x:z:g + h", with_inf),
    ("y ~ g * h + x", with_inf),
    ("y ~ x:z + g", with_huge),
    ("y ~ g:x:z + h", with_huge),
]


def same(a, b, rtol=1e-10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.array_equal(np.isposinf(a), np.isposinf(b))
    assert np.array_equal(np.isneginf(a), np.isneginf(b))
    f = np.isfinite(a) & np.isfinite(b)
    scale = np.maximum(1.0, np.abs(b[f]))
    assert np.all(np.abs(a[f] - b[f]) <= rtol * scale)


@pytest.fixture(params=CASES, ids=[c[0] + "/" + c[1].__name__ for c in CASES])
def design(request):
    f, make_bad = request.param
    D = design_matrix(f, make_bad(make()), na_action="ignore")
    assert not D.structured
    return D, np.asarray(D)


def test_products(design):
    D, X = design
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 2, D.n)
    with np.errstate(all="ignore"):
        b = rng.normal(size=D.p)
        same(D @ b, X @ b)
        B = rng.normal(size=(D.p, 3))
        same(D @ B, X @ B)
        b0 = b.copy()
        b0[0] = np.inf
        same(D @ b0, X @ b0)
        same(D.crossprod(), X.T @ X)
        same(D.crossprod(weights=w), X.T @ (X * w[:, None]))
        Y = rng.normal(size=(D.n, 2))
        same(D.T @ Y, X.T @ Y)
        Y[2, 0] = np.inf
        Y[3, 1] = np.nan
        same(D.T @ Y, X.T @ Y)
        wi = w.copy()
        wi[4] = np.inf
        same(D.crossprod(weights=wi), X.T @ (X * wi[:, None]))
        same(D.sum(), X.sum(axis=0))
        same(D.sum(weights=w), w @ X)
        same(D.sum(axis=1), X.sum(axis=1))


def test_quad_and_finite(design):
    D, X = design
    V = np.cov(np.random.default_rng(2).normal(size=(D.p, 3 * D.p)))
    with np.errstate(all="ignore"):
        same(quadratic_diagonal(D, V), np.sum((X @ V) * X, axis=1), rtol=1e-8)
    assert XtX.design_finite(D) == bool(np.all(np.isfinite(X)))


def test_moments_and_statistics(design):
    D, X = design
    rng = np.random.default_rng(4)
    z = rng.normal(size=D.n)
    w = rng.uniform(0.5, 2, D.n)
    with np.errstate(all="ignore"):
        m = moments(D, z, weights=w)
        same(m["xtx"], X.T @ (X * w[:, None]))
        same(m["xty"], X.T @ (w * z))
        assert np.isclose(m["yty"], np.sum(w * z * z))
        by = rng.integers(0, 3, D.n)
        s = XtX.design_statistic(D, "sum", by=by, weights=w)
        exp = np.vstack([(X * w[:, None])[by == k].sum(axis=0) for k in range(3)])
        same(s.to_numpy(), exp)
        mean = XtX.design_statistic(D, "mean")
        same(mean, X.mean(axis=0))


def test_missing_factor_code_is_nan():
    D = design_matrix("y ~ g * x + h", make())
    assert D.structured
    # A missing code (below every level) makes the term's columns NaN.
    # Bind replacement codes so the original design stays immutable.
    def missing(buffer):
        if buffer.array.ndim == 2:
            return buffer.array
        codes = buffer.array.copy()
        codes[2] = 0
        return codes

    D = XtX.Design(structure=D._structure.map_buffers(missing))
    X = np.asarray(D)
    assert np.isnan(X).any()
    assert not D.structured
    assert not XtX.design_finite(D)
    b = np.arange(1.0, D.p + 1)
    with np.errstate(all="ignore"):
        same(D @ b, X @ b)
        same(D.crossprod(), X.T @ X)


def test_overflow_in_a_product():
    d = make()
    d["x"] = 1e200
    d["z"] = 1e200
    D = design_matrix("y ~ x:z + g", d)
    X = np.asarray(D)
    assert not XtX.design_finite(D)
    assert not np.all(np.isfinite(X))
    with np.errstate(all="ignore"):
        same(D @ np.ones(D.p), X @ np.ones(D.p))


def test_entries_are_the_dense_values_bit_for_bit(design):
    # X @ I through the row kernel sums each entry with zeros: it is the
    # entry itself, so the order of the products must be formulaic's
    D, X = design
    with np.errstate(all="ignore"):
        assert np.array_equal(D @ np.eye(D.p), X @ np.eye(D.p), equal_nan=True)


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("weight", [1e-300, -1e-300])
def test_extreme_weight_symmetry(dense, weight):
    data = pd.DataFrame({"x": [1e-200], "y": [1.]})
    base = XtX.from_array(data.to_numpy()) if dense else design_matrix("0 + x + y", data)
    D = base * 1e150
    expected = np.sign(weight) * np.array([[0., 1e-200], [1e-200, 1.]])
    for gram in (D.crossprod(weights=[weight]), moments(D, [1.], weights=[weight])["xtx"]):
        np.testing.assert_allclose(gram, expected, atol=0)
        np.testing.assert_array_equal(gram, gram.T)


def test_extreme_scale_structured_base():
    base = design_matrix("0 + x", pd.DataFrame({"x": [1e-40]}))
    assert base.structured
    D = base * 1e155
    X = D.to_numpy()
    with np.errstate(over="raise"):
        np.testing.assert_allclose(D.crossprod(), X.T @ X)
        np.testing.assert_allclose(quadratic_diagonal(D, [[1.]]), X[:, 0] ** 2)


@pytest.mark.parametrize("dense", [False, True])
def test_weighted_exponent_range(dense):
    data = pd.DataFrame({"x": [1e200], "y": [1e-280]})
    D = XtX.from_array(data.to_numpy()) if dense else design_matrix("0+x+y", data)
    np.testing.assert_array_equal(D[...].to_numpy(), D.to_numpy())
    G = D.crossprod(weights=[1e-100])
    # Multiplying w and y first loses the product of x and y.
    np.testing.assert_array_equal(G, G.T)
    assert_sums(G, data, data, [1e-100])
    data = pd.DataFrame({"x": [1e40]})
    D = XtX.from_array(data.to_numpy()) if dense else design_matrix("0+x", data)
    w = y = np.array([1e-180])
    # Apply the weights to the design first to avoid underflow in w * y.
    out = dict(xty=((D * 1e100) * w).T @ y)
    np.testing.assert_allclose(out["xty"], [1e-220], atol=0)
