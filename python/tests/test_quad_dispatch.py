"""Quadratic forms against independent row references across widths and scales."""

from fractions import Fraction
from math import fsum

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from _roundoff import assert_within_roundoff
from formulaic import model_matrix

import XtX
from XtX import quadratic_diagonal
from XtX import _ops, _rows


def _data(n=4000):
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        dict(
            y=rng.normal(size=n),
            x=rng.normal(size=n),
            f=pd.Categorical(rng.choice(list("abcdefghij"), n)),
            g=pd.Categorical(rng.choice([f"g{i:03d}" for i in range(40)], n)),
        )
    )


def _V(p, sym=True, seed=3):
    A = np.random.default_rng(seed).normal(size=(p, p))
    return A.T @ A if sym else A


def _reference(X, V, *, exact=False):
    # Work only on the support of each row. The wide fixture has at most
    # five active columns, so neither X V nor an n by n product is needed.
    value, magnitude, count = [], [], []
    number = Fraction.from_float if exact else float
    for row in X:
        active = [(i, number(float(row[i]))) for i in np.flatnonzero(row)]
        terms = [x * number(float(V[i, j])) * y for i, x in active for j, y in active]
        count.append(len(terms))
        value.append(float(sum(terms)) if exact else fsum(terms))
        magnitude.append(fsum(map(abs, terms)))
    return np.array(value), np.array(magnitude), np.array(count)


@pytest.mark.parametrize("formula", ["y ~ f * g + x", "y ~ f * x"])
@pytest.mark.parametrize("sym", [True, False])
def test_quadratic_forms_on_factor_interactions(formula, sym):
    d = _data()
    D = design_matrix(formula, d)
    X = model_matrix(formula, d).rhs.to_numpy(dtype=float)
    V = _V(D.p, sym=sym)
    ref = _reference(X, V)
    for evaluate in (quadratic_diagonal, _rows.quad, _ops.quad):
        assert_within_roundoff(evaluate(D, V), *ref)


def test_exact_signed_residual_after_diagonal_cancellation():
    x = np.array([1., -1., -1., 1.])
    D = design_matrix("~ x", pd.DataFrame({"x": x}))
    V = np.array([[2.**51, .5], [.5, -2.**51]])
    # The two diagonal contributions cancel and the cross terms sum to x.
    for evaluate in (quadratic_diagonal, _rows.quad, _ops.quad):
        np.testing.assert_array_equal(evaluate(D, V), x)


@pytest.mark.parametrize("sym", [True, False])
def test_extreme_covariance_entries(sym):
    d = _data(160)
    d.loc[0, "x"] = 0.
    d.loc[0, "f"] = "a"  # only the intercept survives, even for tiny V[0, 0]
    D = design_matrix("y ~ f * x", d)
    X = model_matrix("y ~ f * x", d).rhs.to_numpy(dtype=float)
    V = _V(D.p, sym=sym)
    for k in (1e-120, -1e-120, 1e120, -1e120):
        V[0, 0] = k
        ref = _reference(X, V, exact=True)
        for evaluate in (quadratic_diagonal, _rows.quad):
            got = evaluate(D, V)
            assert got[0] == k
            assert_within_roundoff(got, *ref)


@pytest.mark.parametrize("k", [0., 1e-101, 1e-100, -1e100, -1e101])
def test_single_coefficient_at_product_range_boundaries(k):
    d = pd.DataFrame({"x": [0., 1., -2., .5]})
    D = design_matrix("0 + x", d)
    for X in (D, d.to_numpy(), XtX.from_array(d.to_numpy())):
        np.testing.assert_array_equal(quadratic_diagonal(X, [[k]]), [0., k, 4 * k, k / 4])


@pytest.mark.parametrize("k", [np.nan, np.inf, -np.inf])
def test_nonfinite_covariance_is_rejected(k):
    D = design_matrix("~ x * f", _data(50))
    V = np.eye(D.p)
    V[0, -1] = k
    for X in (D, np.asarray(D), D[:, ::-1]):
        with pytest.raises(ValueError, match="finite"):
            quadratic_diagonal(X, V)


def test_weighted_diagonal_at_and_beyond_the_entry_bounds():
    # Squaring first would lose every nonzero entry to underflow or overflow.
    X = XtX.from_array(np.diag([0., 1e-200, -1e200, 1e-201, 1e201]))
    w = np.array([1., 1e100, 1e-100, 1e100, 1e-100])
    expected = [0., 1e-300, 1e300, 1e-302, 1e302]
    np.testing.assert_allclose(XtX.gram_diagonal(X, weights=w), expected, rtol=1e-15, atol=0.)


@pytest.mark.parametrize("sign", [1., -1.])
def test_quadratic_overflow_is_local_and_signed(sign):
    d = _data()
    d["x"] = np.resize([0., 2., -2.**520, 2.**520], len(d))
    D = design_matrix("y ~ f * x", d)
    V = np.zeros((D.p, D.p))
    i = list(D.columns).index("x")
    # x squared overflows on half the rows, even when x V x' is finite.
    for weight, large in ((2.**-200, 2.**840), (1., np.inf)):
        V[i, i] = sign * weight
        expected = sign * np.resize([0., 4 * weight, large, large], D.n)
        for evaluate in (quadratic_diagonal, _rows.quad):
            np.testing.assert_array_equal(evaluate(D, V), expected)


def test_quadratic_forms_leave_out_terms_without_changing_them():
    d = _data(300)
    d.loc[3, "x"] = 0.0
    formula = "y ~ f * x + g"
    shifted, changed = d.assign(x=d.x + 1), d.assign(f="b")
    D = design_matrix(formula, d)
    E = D.model_spec.get_model_matrix(shifted).__wrapped__
    F = D.model_spec.get_model_matrix(changed).__wrapped__
    mm = model_matrix(formula, d).rhs
    base = mm.to_numpy(dtype=float)
    plus = mm.model_spec.get_model_matrix(shifted).to_numpy(dtype=float)
    other = mm.model_spec.get_model_matrix(changed).to_numpy(dtype=float)
    s = np.random.default_rng(1).uniform(1, 2, D.n)
    scale = s[:, None]
    at = {nm: j for j, nm in enumerate(D.columns)}
    keeps = [[at["x"]], [at["x"], at["f[T.c]"]], [at["f[T.b]"], at["x"], 0], [5, 5, at["x"]], list(range(D.p))[::-1], [0]]
    for J, X in ((D, base), (s * D, scale * base), (E - D, plus - base), (F - D, other - base),
                 (s * (E - D), scale * (plus - base)), (s * E - D, scale * plus - base),
                 (D - D, np.zeros_like(base))):
        np.testing.assert_array_equal(np.asarray(J), X)
        for keep in keeps:
            V = _V(len(keep))
            assert_within_roundoff(quadratic_diagonal(J[:, keep], V), *_reference(X[:, keep], V))
        V, b = _V(D.p), np.arange(1.0, D.p + 1)
        out = dict(fit=J @ b, var=quadratic_diagonal(J, V))
        assert_within_roundoff(out["fit"], X @ b, abs(X) @ abs(b), D.p)
        assert_within_roundoff(out["var"], *_reference(X, V))


def test_quadratic_forms_of_designs_with_other_terms():
    x, z = np.random.default_rng(2).normal(size=(2, 50))
    D1 = XtX.from_blocks([dict(names=["a", "b"], values=[x, z])], n=50)
    D0 = XtX.from_blocks([dict(names=["a"], values=[z]), dict(names=["b"], values=[x])], n=50)
    J, V = D1 - D0, _V(2)
    X = np.column_stack([x - z, z - x])
    assert_within_roundoff(quadratic_diagonal(J[:, [1]], V[1:, 1:]), *_reference(X[:, [1]], V[1:, 1:]))
    out = dict(fit=J @ np.ones(2), var=quadratic_diagonal(J, V))
    np.testing.assert_array_equal(out["fit"], np.zeros(len(x)))
    assert_within_roundoff(out["var"], *_reference(X, V))


def test_repeated_factor_prediction_reads_current_codes_and_scales():
    from XtX import _core

    codes = np.array([2, 2, 1, 3, 2, 3, 1], dtype=np.int32)
    factor = ("f", 0, codes, (np.arange(3, dtype=np.int32), 3))
    D = _core.Design(len(codes), 4, [(0, 1, []), (1, 3, [factor])])
    b = np.arange(4.0)
    V = np.diag(b**2)
    # Input arrays are borrowed. A zero code denotes a missing value.
    for code in (2, 3, 0, 1):
        codes[0] = code
        y = np.where(codes == 0, np.nan, codes)
        xb = _core.rows(0, D, b, None, 1, 2)[:, 0]
        q = _core.rows(3, D, V, None, 1, 2)
        np.testing.assert_array_equal(xb, y)
        np.testing.assert_array_equal(q, y**2)
    scale = np.arange(len(codes), dtype=float)
    scaled = (D, scale, None, None, None)
    xb = _core.rows(0, scaled, b, None, 1, 2)[:, 0]
    q = _core.rows(3, scaled, V, None, 1, 2)
    np.testing.assert_array_equal(xb, scale * codes)
    np.testing.assert_array_equal(q, (scale * codes)**2)
