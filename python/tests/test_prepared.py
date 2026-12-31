"""Contracts for the private in-memory reduction experiment."""

from decimal import Decimal, localcontext
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX._prepared import prepare
from _frames import design_matrix


LOGIT = """
eta = project(X, b) + offset
p = expit(eta)
q = expit(-eta)
loss = a * (y * softplus(-eta) + (1 - y) * softplus(eta))
u = a * ((1 - y) * p - y * q)
w = a * p * q
output value = sum(loss)
output gradient = transpose(X, u)
output hessian = contract(X, w, X)
"""

POISSON = """
eta = project(X, beta) + offset
mu = exp(eta)
loss = mu - y * eta
residual = mu - y
output curvature = contract(X, mu, X)
output objective = sum(loss)
output slope = transpose(X, residual)
"""


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.fixture(params=["array", "dense", "factor"])
def design(request):
    # Cross several tile boundaries and finish with a short tile.
    n = 8197
    x = np.linspace(-2, 2, n)
    f = np.resize(["a", "b", "c", "c", "a"], n)
    X = np.column_stack([np.ones(n), f == "b", f == "c", x])
    if request.param == "factor":
        D = design_matrix("~ f + x", pd.DataFrame({"x": x, "f": f}))
        np.testing.assert_array_equal(np.asarray(D), X)
    else:
        D = XtX.from_array(X) if request.param == "dense" else X
    return D, X


def test_all_output_masks_and_order(design):
    D, X = design
    rng = np.random.default_rng(32)
    y = rng.integers(0, 2, len(X)).astype(float)
    a = rng.uniform(size=len(X))
    a[::3] = 0.
    offset = rng.normal(size=2 * len(X))[::2]
    b = rng.normal(size=X.shape[1])
    step = prepare(LOGIT, D, fixed={"y": y}, coefficients=["b"], rows=["offset", "a"])
    eta = X @ b + offset
    p = 1 / (1 + np.exp(-eta))
    expected = dict(value=a @ np.logaddexp(0., (1 - 2 * y) * eta),
                    gradient=X.T @ (a * (p - y)),
                    hessian=X.T @ ((a * p * (1 - p))[:, None] * X))
    for size in (1, 2, 3):
        for names in combinations(reversed(expected), size):
            result = step(a=a, offset=offset, b=b, outputs=list(names))
            assert isinstance(result, dict) and tuple(result) == names
            for key in names:
                assert np.shape(result[key]) == np.shape(expected[key])
                np.testing.assert_allclose(result[key], expected[key], rtol=2e-12, atol=1e-10)
            if "hessian" in result:
                np.testing.assert_array_equal(result["hessian"], result["hessian"].T)


@pytest.mark.parametrize("eta", [-1000., -740., -700., -54., -53., -52., -40., 0., 40., 52., 53., 54., 700., 740., 1000.])
@pytest.mark.parametrize("y", [0., 1.])
def test_logit_tails(eta, y):
    step = prepare(LOGIT, np.ones((1, 1)), fixed={"y": np.array([y])}, rows=["offset", "a"])
    got = step(b=np.array([eta]), offset=np.zeros(1), a=np.ones(1))
    # Resolve 1 + exp(-740) before taking the log. Correct rounding to zero
    # is expected at 1000, whereas the tiny values at 40 through 740 must survive.
    with localcontext() as ctx:
        ctx.prec = 350
        x = Decimal(eta)
        t = (-abs(x)).exp()
        loss = max(0, -x if y else x) + (1 + t).ln()
        residual = -1 / (1 + x.exp()) if y else 1 / (1 + (-x).exp())
        curvature = t / (1 + t)**2
    for actual, ref in zip((got["value"], got["gradient"][0], got["hessian"][0, 0]),
                           (loss, residual, curvature)):
        np.testing.assert_allclose(actual, float(ref), atol=0, rtol=4e-15)


def test_literal_probability_difference_is_preserved():
    step = prepare("eta = project(X, b)\np = expit(eta)\nw = p * (1 - p)\noutput H = contract(X, w, X)", np.ones((1, 1)))
    np.testing.assert_array_equal(step(b=np.array([40.]))["H"], [[0.]])


def test_poisson_rebind_and_ownership(design):
    D, X = design
    rng = np.random.default_rng(7)
    y = rng.poisson(1.5, len(X)).astype(float)
    fixed = y.copy()
    b, offset = np.zeros(X.shape[1]), np.zeros(len(X))
    step = prepare(POISSON, D, fixed={"y": fixed}, coefficients="beta", rows=["offset"])
    fixed[:] = 100.
    first = step(beta=b, offset=offset)
    assert list(first) == ["curvature", "objective", "slope"]
    first["slope"][:] = np.nan
    saved = first["curvature"].copy()
    b[:] = rng.uniform(-.3, .3, len(b))
    offset[:] = rng.normal(size=len(X))
    second = step(beta=b, offset=offset)
    eta = X @ b + offset
    mu = np.exp(eta)
    np.testing.assert_allclose(second["slope"], X.T @ (mu - y), rtol=2e-12, atol=1e-10)
    np.testing.assert_allclose(second["curvature"], X.T @ (mu[:, None] * X), rtol=2e-12, atol=1e-10)
    np.testing.assert_allclose(second["objective"], (mu - y * eta).sum(), rtol=2e-12)
    np.testing.assert_array_equal(first["curvature"], saved)
    for name in ("slope", "curvature"):
        assert not np.shares_memory(first[name], second[name])
    direction = np.array([-.5, 1., .2, -.4])
    eps = 1e-5
    left, right = (step(beta=b + h * direction, offset=offset, outputs=["objective", "slope"])
                   for h in (-eps, eps))
    np.testing.assert_allclose((right["objective"] - left["objective"]) / (2 * eps),
                               second["slope"] @ direction, rtol=2e-8)
    np.testing.assert_allclose((right["slope"] - left["slope"]) / (2 * eps),
                               second["curvature"] @ direction, rtol=2e-8)


def test_signed_curvature_and_design_snapshot():
    X = np.asfortranarray([[1., 2.], [1., -1.], [1., 0.]])
    original = X.copy()
    step = prepare("eta = project(X, b)\noutput H = contract(X, eta, X)", X)
    X[:] = np.nan
    b = np.array([0., 1.])
    H = step(b=b)["H"]
    np.testing.assert_array_equal(H, original.T @ ((original @ b)[:, None] * original))
    np.testing.assert_array_equal(H, H.T)


def test_dead_arithmetic_is_not_checked_and_errors_do_not_poison_next_call():
    spec = """eta = project(X, b)
bad = log(z) + eta
output slope = transpose(X, eta)
output value = sum(bad)
"""
    step = prepare(spec, np.ones((3, 1)), rows=["z"])
    b = np.array([2.])
    for bad in (-1., np.nan):
        z = np.full(3, bad)
        np.testing.assert_array_equal(step(b=b, z=z, outputs=["slope"])["slope"], [6.])
        with pytest.raises(ValueError):
            step(b=b, z=z)
        z[:] = 1
        assert step(b=b, z=z, outputs=["value"]) == {"value": 6.}
    with pytest.raises(ValueError):
        step(b=b, z=np.ones(2), outputs=["slope"])


def test_unary_and_binary_operations():
    spec = """v = project(X, b)
r = sqrt(abs(v)) / 2 + log1p(abs(v)) - expm1(v * 1e-2)
output score = transpose(X, r)
"""
    X = np.array([[-1.], [0.], [2.]])
    v = X[:, 0]
    r = np.sqrt(abs(v)) / 2 + np.log1p(abs(v)) - np.expm1(.01 * v)
    np.testing.assert_allclose(prepare(spec, X)(b=np.ones(1))["score"], X.T @ r)


@pytest.mark.parametrize("body", [
    "v = eta\nv = 2 * eta", "v = eta\neta = v", "v = w\nw = eta", "v = b + eta", "v = X * eta", "v = exp(eta, eta)",
    "v = eta[0]", "v = ifelse(eta, 1, 0)", "v = object.method(eta)", "v = 1e999 * eta",
    "v = eta +", "v = (eta", "v = eta; v = 2", "v = eta\noutput another = sum(v)",
    "output intermediate = transpose(X, eta)\nv = intermediate + eta",
    "v = eta\noutput objective = transpose(X, v)", "v = eta" + " + eta" * 160,
])
def test_invalid_specification(body):
    spec = f"eta = project(X, b)\n{body}\noutput objective = sum(v)"
    with pytest.raises(ValueError):
        prepare(spec, np.ones((3, 2)))


def test_unsupported_function_has_a_location_and_alternative():
    with pytest.raises(ValueError, match="expit") as err:
        prepare("eta = project(X, b)\np = plogis(eta)\noutput objective = sum(p)", np.ones((3, 2)))
    assert "line 2" in str(err.value)


def test_input_output_names_and_shapes():
    X = np.ones((3, 2))
    y, offset, b = np.zeros(3), np.zeros(3), np.ones(2)
    for rows in (["offset", "y"], ["offset", "offset"], ["offset", "b"], ["offset", "outputs"]):
        with pytest.raises(ValueError):
            prepare(POISSON.replace("beta", "b"), X, fixed={"y": y}, rows=rows)
    with pytest.raises(ValueError):
        prepare(POISSON, X, fixed={"y": y[:-1]}, coefficients="beta", rows=["offset"])
    step = prepare(POISSON, X, fixed={"y": y}, coefficients="beta", rows=["offset"])
    for changes in ({"beta": y}, {"offset": b}, {"offset": X}, {"unknown": b}, {"y": y},
                    {"outputs": ["no_such_output"]}, {"outputs": ["slope", "slope"]}, {"outputs": []}):
        with pytest.raises(ValueError):
            step(**({"beta": b, "offset": offset} | changes))
    with pytest.raises(ValueError):
        step(beta=b)
    assert step(beta=b, offset=offset, outputs=["objective"])["objective"] == pytest.approx(3 * np.exp(2))


def test_prepared_wide_float_columns_and_coefficients():
    X = np.array([[True, False], [True, True], [False, True]])
    b = np.array([[2], [3]], dtype=np.longdouble)
    z = np.arange(6, dtype=np.longdouble)[::2, None]
    spec = """eta = project(X, b)
output value = sum(eta + z)
output gradient = transpose(X, z)
"""
    dynamic = prepare(spec, X, rows=["z"])
    fixed = prepare(spec, X, fixed={"z": z})
    for result in (dynamic(b=b, z=z), fixed(b=b)):
        assert result["value"] == 16.
        np.testing.assert_array_equal(result["gradient"], [2., 6.])
        assert result["gradient"].dtype == np.float64


def test_dormant_masked_operands_are_validated_without_conversion():
    spec = """eta = project(X, b)
output value = sum(eta)
output gradient = transpose(X, z)
"""
    X = np.ones((3, 1))
    step = prepare(spec, X, rows="z")

    class Dormant(np.ma.MaskedArray):
        def astype(self, *args, **kwargs):
            raise AssertionError("dormant operand converted")

    z = np.ma.array([2, 3, 4], mask=[False, True, False])
    assert step(b=[1], z=z.view(Dormant), outputs="value") == {"value": 3.}
    frozen = prepare(spec, X, fixed={"z": z.view(Dormant)})
    assert frozen(b=[1], outputs="value") == {"value": 3.}
    masked_b = np.ma.array([2], mask=True)
    result = step(b=masked_b.view(Dormant), z=[2, 3, 4], outputs="gradient")
    np.testing.assert_array_equal(result["gradient"], [9.])
    with pytest.raises(ValueError, match="length"):
        step(b=[1], z=z[:2], outputs="value")
    with pytest.raises(ValueError, match="non-finite"):
        step(b=[1], z=z)
    with pytest.raises(ValueError, match="non-finite"):
        step(b=masked_b, z=[2, 3, 4])
    fixed = prepare(spec, X, fixed={"z": z})
    z.mask[:] = False
    with pytest.raises(ValueError, match="non-finite"):
        fixed(b=[1])
    np.testing.assert_array_equal(step(b=[1], z=z)["gradient"], [9.])


def test_mixed_product_bands_and_shared_sum():
    spec = """eta = project(X, b)
v = y + eta
output f = sum(v)
output g = transpose(X, v)
output H = contract(X, v, X)"""
    # Include a signed value, the least subnormal and the boundary between bands.
    y = np.array([1., -1e-180, 1e-305, 2.**-1074, 2.**-768])
    data = pd.DataFrame({"f": pd.Categorical(list("abcde"))})
    for X in (np.eye(5), design_matrix("~ 0 + f", data)):
        step = prepare(spec, X, rows="y")
        out = step(b=np.zeros(5), y=y)
        assert out["f"] == 1.
        np.testing.assert_array_equal(out["g"], y)
        np.testing.assert_allclose(out["H"], np.diag(y), rtol=8 * np.finfo(float).eps, atol=0)
        with pytest.raises(ValueError):
            step(b=np.zeros(5), y=y * 1e101)
        with pytest.raises(ValueError):
            step(b=np.zeros(5), y=np.full(5, np.inf))
        np.testing.assert_array_equal(step(b=np.zeros(5), y=-y, outputs="g")["g"], -y)


def test_snapshot_owns_subclass_payload():
    class ViewCopy(np.ndarray):
        def copy(self):
            return self

    a = np.array([1., 2.]).view(ViewCopy)
    step = prepare("z = project(X,b)\noutput f = sum(z+a)", np.ones((2, 1)), fixed={"a": a})
    a[:] = 0
    assert step(b=[1])["f"] == 5.


def test_output_selection_preserves_cancelling_predictor():
    data = pd.DataFrame(np.ones((30, 4)), columns=["x1", "x2", "x3", "x4"])
    X = design_matrix("~ x1 + x2 + x3 + x4", data)
    b = np.array([1., 1e16, -1e16, 0., 0.])
    step = prepare("z = project(X,b)\noutput v = sum(exp(z))\noutput H = contract(X,1,X)", X)
    assert step(b=b, outputs="v")["v"] == step(b=b)["v"]
