"""Contracts for compiled and prepared row reductions."""

from decimal import Decimal, localcontext
from itertools import combinations
from types import FunctionType

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import XtX
from XtX import design_compile, design_own, design_prepare
from _frames import design_matrix
from _sums import EXACT, LEVEL, NUMERIC, assert_sums


def logit(X, b, y, offset, a):
    eta = X @ b + offset
    p = expit(eta)
    q = expit(-eta)
    tail = np.log1p(np.exp(-np.abs(eta)))
    loss = a * (y * (tail + np.maximum(-eta, 0)) + (1 - y) * (tail + np.maximum(eta, 0)))
    u = a * ((1 - y) * p - y * q)
    w = a * p * q
    return dict(value=np.sum(loss), gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


def poisson(X, y, offset, beta):
    eta = X @ beta + offset
    mu = np.exp(eta)
    loss = mu - y * eta
    residual = mu - y
    gram = X.T @ (X * mu[:, None])
    return {"curvature": gram, "objective": np.sum(loss), "slope": X.T @ residual}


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


def test_reductions_without_coefficients(design):
    def products(X, w, y):
        return dict(gram=X.T @ (w[:, None] * X), score=X.T @ y, total=np.sum(y))

    D, X = design
    w = np.resize([1., -2., 0., 3.], len(X))
    y = np.linspace(-1., 2., len(X))
    ref = products(X, w, y)
    step = design_prepare(products, D, coefficients=None, rows=["w", "y"])
    invalid = np.full(len(X), np.nan)
    for names in (None, ("score", "gram"), ("total", "score"), ("gram",), ("score",), ("total",)):
        keys = tuple(ref) if names is None else names
        got = step(y=invalid if keys == ("gram",) else y, w=w if "gram" in keys else invalid, outputs=names)
        assert tuple(got) == keys
        for name in keys:
            assert np.shape(got[name]) == np.shape(ref[name])
            np.testing.assert_allclose(got[name], ref[name], rtol=2e-12, atol=1e-10)
        if "gram" in keys:
            np.testing.assert_array_equal(got["gram"], got["gram"].T)
    with pytest.raises(ValueError):
        step(w=invalid, y=y, outputs="gram")
    with pytest.raises(ValueError):
        step(w=w, y=invalid, outputs="score")
    with pytest.raises(ValueError):
        step(w=w, y=y, b=np.zeros(X.shape[1]))
    with pytest.raises(ValueError):
        design_prepare(products, D, rows=["w", "y"])

    fixed = design_prepare(products, D, coefficients=None, fixed={"y": y, "w": w})
    got = fixed()
    assert tuple(got) == tuple(ref)
    for key, value in got.items():
        np.testing.assert_allclose(value, ref[key], rtol=2e-12, atol=1e-10)


def test_all_output_masks_and_order(design):
    D, X = design
    rng = np.random.default_rng(32)
    y = rng.integers(0, 2, len(X)).astype(float)
    a = rng.uniform(size=len(X))
    a[::3] = 0.
    offset = rng.normal(size=2 * len(X))[::2]
    b = rng.normal(size=X.shape[1])
    step = design_prepare(logit, D, fixed={"y": y}, coefficients=["b"], rows=["offset", "a"])
    eta = X @ b + offset
    p = 1 / (1 + np.exp(-eta))
    expected = dict(value=a @ np.logaddexp(0., (1 - 2 * y) * eta),
                    gradient=X.T @ (a * (p - y)),
                    hessian=X.T @ ((a * p * (1 - p))[:, None] * X))
    ordinary = logit(X, b, y, offset, a)
    for key, value in ordinary.items():
        np.testing.assert_allclose(value, expected[key], rtol=2e-12, atol=1e-10)
    for size in (1, 2, 3):
        for names in combinations(reversed(expected), size):
            result = step(a=a, offset=offset, b=b, outputs=list(names))
            assert isinstance(result, dict) and tuple(result) == names
            for key in names:
                assert np.shape(result[key]) == np.shape(expected[key])
                np.testing.assert_allclose(result[key], ordinary[key], rtol=2e-12, atol=1e-10)
            if "hessian" in result:
                np.testing.assert_array_equal(result["hessian"], result["hessian"].T)


@pytest.mark.parametrize("eta", [-1000., -740., -700., -54., -53., -52., -40., 0., 40., 52., 53., 54., 700., 740., 1000.])
@pytest.mark.parametrize("y", [0., 1.])
def test_logit_tails(eta, y):
    X, response = np.ones((1, 1)), np.array([y])
    args = dict(b=np.array([eta]), offset=np.zeros(1), a=np.ones(1))
    ordinary = logit(X, y=response, **args)
    step = design_prepare(logit, X, fixed={"y": response}, rows=["offset", "a"])
    got = step(**args)
    if abs(eta) <= 700:
        for name in ordinary:
            np.testing.assert_allclose(got[name], ordinary[name], atol=0, rtol=4e-15)
    # Resolve 1 + exp(-740) before taking the log. Correct rounding to zero
    # is expected at 1000, whereas the tiny values at 40 through 740 must survive.
    with localcontext() as ctx:
        ctx.prec = 350
        x = Decimal(eta)
        t = (-abs(x)).exp()
        loss = max(0, -x if y else x) + (1 + t).ln()
        residual = -1 / (1 + x.exp()) if y else 1 / (1 + (-x).exp())
        curvature = t / (1 + t)**2
    # SciPy may underflow expit(-740) to zero. The prepared operations
    # must still agree with the decimal reference for those observations.
    for actual, ref in zip((got["value"], got["gradient"][0], got["hessian"][0, 0]),
                           (loss, residual, curvature)):
        np.testing.assert_allclose(actual, float(ref), atol=0, rtol=4e-15)


def test_literal_probability_difference_is_preserved():
    def literal(X, b):
        eta = X @ b
        p = expit(eta)
        w = p * (1 - p)
        return dict(H=X.T @ (w[:, None] * X))

    step = design_prepare(literal, np.ones((1, 1)))
    np.testing.assert_array_equal(step(b=np.array([40.]))["H"], [[0.]])


def test_poisson_rebind_and_ownership(design):
    D, X = design
    rng = np.random.default_rng(7)
    y = rng.poisson(1.5, len(X)).astype(float)
    fixed = y.copy()
    b, offset = np.zeros(X.shape[1]), np.zeros(len(X))
    step = design_prepare(poisson, D, fixed={"y": fixed}, coefficients="beta", rows=["offset"])
    fixed[:] = 100.
    first = step(beta=b, offset=offset)
    assert list(first) == ["curvature", "objective", "slope"]
    first["slope"][:] = np.nan
    saved = first["curvature"].copy()
    b[:] = rng.uniform(-.3, .3, len(b))
    offset[:] = rng.normal(size=len(X))
    second = step(beta=b, offset=offset)
    ordinary = poisson(X, y, offset, b)
    for key in ordinary:
        np.testing.assert_allclose(second[key], ordinary[key], rtol=2e-12, atol=1e-10)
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

    def signed(X, b):
        eta = X @ b
        return dict(H=X.T @ (eta[:, None] * X))

    step = design_prepare(signed, X)
    X[:] = np.nan
    b = np.array([0., 1.])
    H = step(b=b)["H"]
    np.testing.assert_array_equal(H, original.T @ ((original @ b)[:, None] * original))
    np.testing.assert_array_equal(H, H.T)


def test_dead_arithmetic_is_not_checked_and_errors_do_not_poison_next_call():
    def trial(X, b, z):
        eta = X @ b
        bad = np.log(z) + eta
        return dict(slope=X.T @ eta, value=np.sum(bad))

    step = design_prepare(trial, np.ones((3, 1)), rows=["z"])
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
    def transform(X, b):
        v = X @ b
        r = np.sqrt(np.abs(v)) / 2 + np.log1p(np.abs(v)) - np.expm1(v * 1e-2)
        return dict(score=X.T @ r)

    X = np.array([[-1.], [0.], [2.]])
    v = X[:, 0]
    r = np.sqrt(abs(v)) / 2 + np.log1p(abs(v)) - np.expm1(.01 * v)
    np.testing.assert_allclose(design_prepare(transform, X)(b=np.ones(1))["score"], X.T @ r)


def test_only_source_defined_functions():
    X = np.ones((3, 2))
    for invalid in ("def f(X, b): return dict(value=np.sum(X @ b))", lambda X, b: dict(value=np.sum(X @ b))):
        with pytest.raises(ValueError, match="source-defined"):
            design_prepare(invalid, X)

    def unavailable(X, b):
        return dict(value=np.sum(X @ b))

    missing = FunctionType(unavailable.__code__.replace(co_filename="<no-source>"), globals())
    with pytest.raises(ValueError, match="source"):
        design_prepare(missing, X)


def test_unsupported_statements_never_execute():
    effects = []

    def side_effect(X, b):
        effects.append("ran")
        return dict(value=np.sum(X @ b))

    def branch(X, b):
        if b[0]:
            return dict(value=np.sum(X @ b))
        return dict(value=np.sum(-(X @ b)))

    def unknown(X, b):
        eta = X @ b
        return dict(value=np.sum(np.sin(eta)))

    for fun, line in ((side_effect, 2), (branch, 2), (unknown, 3)):
        with pytest.raises(ValueError, match=f"line {line}"):
            design_prepare(fun, np.ones((3, 2)))
    assert not effects


def test_shadowed_names_are_not_intrinsics():
    def ordinary(X, b):
        p = expit(X @ b)
        return dict(value=np.sum(p))

    def unexpected(*args, **kwargs):
        raise AssertionError("a shadowed function was called")

    class FakeNumpy:
        def __getattr__(self, name):
            raise AssertionError("a shadowed namespace was read")

    for name, fake in (("np", FakeNumpy()), ("expit", unexpected), ("dict", unexpected)):
        shadowed = FunctionType(ordinary.__code__, {**globals(), name: fake})
        with pytest.raises(ValueError, match="shadowed"):
            design_prepare(shadowed, np.ones((3, 2)))


def test_invalid_dependencies_and_shapes_rejected_before_invocation():
    def rebound(X, b):
        eta = X @ b
        eta = eta + 1
        return dict(value=np.sum(eta))

    def indexing(X, b):
        eta = X @ b
        return dict(value=np.sum(eta[1:]))

    def reduced_operand(X, b):
        eta = X @ b
        total = np.sum(eta)
        return dict(value=total, gradient=X.T @ (eta - total))

    def repeated_reduction(X, b):
        eta = X @ b
        return dict(first=np.sum(eta), second=np.sum(-eta))

    def wrong_domain(X, b):
        eta = X @ b
        return dict(value=np.sum(b + eta))

    def nonfinite_literal(X, b):
        eta = X @ b
        return dict(value=np.sum(eta * 1e999))

    def rounded_integer(X, b):
        return dict(value=np.sum(X @ b + (9007199254740993 - 9007199254740992)))

    def invalid_unused_product(X, b):
        eta = X @ b
        bad = X.T @ 1.
        return dict(value=np.sum(eta))

    # Only reachable reductions enter the plan. An invalid live operand still fails.
    X, b = np.ones((3, 2)), np.ones(2)
    assert design_prepare(invalid_unused_product, X)(b=b) == {"value": 6.}
    assert design_prepare(repeated_reduction, X)(b=b) == repeated_reduction(X, b)

    def invalid_product(X, b):
        eta = X @ b
        return dict(value=np.sum(eta), score=X.T @ 1.)

    for fun in (invalid_product, rounded_integer, rebound, indexing, reduced_operand, wrong_domain, nonfinite_literal):
        with pytest.raises(ValueError):
            design_prepare(fun, np.ones((3, 2)))


def test_input_output_names_and_shapes():
    X = np.ones((3, 2))
    y, offset, b = np.zeros(3), np.zeros(3), np.ones(2)
    for rows in ([], ["other"], ["offset", "y"], ["offset", "offset"], ["offset", "beta"], ["offset", "outputs"]):
        with pytest.raises(ValueError):
            design_prepare(poisson, X, fixed={"y": y}, coefficients="beta", rows=rows)
    with pytest.raises(ValueError):
        design_prepare(poisson, X, fixed={"y": y[:-1]}, coefficients="beta", rows=["offset"])
    step = design_prepare(poisson, X, fixed={"y": y}, coefficients="beta", rows=["offset"])
    for changes in ({"beta": b[:, None]}, {"offset": offset[:, None]}, {"beta": y}, {"offset": b}, {"offset": X}, {"unknown": b}, {"y": y},
                    {"outputs": ["no_such_output"]}, {"outputs": ["slope", "slope"]}, {"outputs": []}):
        with pytest.raises(ValueError):
            step(**({"beta": b, "offset": offset} | changes))
    with pytest.raises(ValueError):
        step(beta=b)
    assert step(beta=b, offset=offset, outputs=["objective"])["objective"] == pytest.approx(3 * np.exp(2))


def test_prepared_wide_float_columns_and_coefficients():
    X = np.array([[True, False], [True, True], [False, True]])
    b = np.array([2, 3], dtype=np.longdouble)
    z = np.arange(6, dtype=np.longdouble)[::2]

    def products(X, b, z):
        eta = X @ b
        return dict(value=np.sum(eta + z), gradient=X.T @ z)

    dynamic = design_prepare(products, X, rows=["z"])
    fixed = design_prepare(products, X, fixed={"z": z})
    for result in (dynamic(b=b, z=z), fixed(b=b)):
        assert result["value"] == 16.
        np.testing.assert_array_equal(result["gradient"], [2., 6.])
        assert result["gradient"].dtype == np.float64


def test_dormant_masked_operands_are_validated_without_conversion():
    def products(X, b, z):
        eta = X @ b
        return dict(value=np.sum(eta), gradient=X.T @ z)

    X = np.ones((3, 1))
    step = design_prepare(products, X, rows="z")

    class Dormant(np.ma.MaskedArray):
        def astype(self, *args, **kwargs):
            raise AssertionError("dormant operand converted")

    z = np.ma.array([2, 3, 4], mask=[False, True, False])
    assert step(b=[1], z=z.view(Dormant), outputs="value") == {"value": 3.}
    frozen = design_prepare(products, X, fixed={"z": z.view(Dormant)})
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
    fixed = design_prepare(products, X, fixed={"z": z})
    z.mask[:] = False
    with pytest.raises(ValueError, match="non-finite"):
        fixed(b=[1])
    np.testing.assert_array_equal(step(b=[1], z=z)["gradient"], [9.])


def test_mixed_product_range_and_shared_sum():
    def mixed(X, b, y):
        eta = X @ b
        v = y + eta
        return dict(f=np.sum(v), g=X.T @ v, H=X.T @ (v[:, None] * X))

    # Include a signed value, the least subnormal and a very small power of two.
    y = np.array([1., -1e-180, 1e-305, 2.**-1074, 2.**-768])
    data = pd.DataFrame({"f": pd.Categorical(list("abcde"))})
    for X in (np.eye(5), design_matrix("~ 0 + f", data)):
        step = design_prepare(mixed, X, rows="y")
        out = step(b=np.zeros(5), y=y)
        assert out["f"] == 1.
        np.testing.assert_array_equal(out["g"], y)
        np.testing.assert_allclose(out["H"], np.diag(y), rtol=8 * np.finfo(float).eps, atol=0)
        # The general executor accepts finite weights beyond the old tile limit.
        large = y * 1e101
        scaled = step(b=np.zeros(5), y=large)
        np.testing.assert_array_equal(scaled["g"], large)
        np.testing.assert_array_equal(scaled["H"], np.diag(large))
        with pytest.raises(ValueError):
            step(b=np.zeros(5), y=np.full(5, 1e308))  # finite rows, overflowing sum
        with pytest.raises(ValueError):
            step(b=np.zeros(5), y=np.full(5, np.inf))
        np.testing.assert_array_equal(step(b=np.zeros(5), y=-y, outputs="g")["g"], -y)


def test_snapshot_owns_subclass_payload(monkeypatch):
    import gc
    import weakref
    from XtX import _core

    class ViewCopy(np.ndarray):
        def copy(self, *args, **kwargs):
            return self

    prepare_dense = _core.prepare_dense
    handles = []

    def checked(X):
        capsule = prepare_dense(X)
        handles.append(type(capsule).__name__)
        return capsule

    monkeypatch.setattr(_core, "prepare_dense", checked)

    def total(X, b, a):
        z = X @ b
        return dict(f=np.sum(z + a))

    a = np.array([1., 2.]).view(ViewCopy)
    X = np.asfortranarray([[1., 2.], [3., 4.]]).view(ViewCopy)
    original = weakref.ref(X)
    step = design_prepare(total, X, fixed={"a": a})
    a[:] = 0
    X[:] = np.nan
    assert handles == ["PyCapsule"]
    X.resize((4, 1))
    del X
    gc.collect()
    assert original() is None
    assert step(b=[1., 2.])["f"] == 19.


def test_output_selection_preserves_cancelling_predictor():
    data = pd.DataFrame(np.ones((30, 4)), columns=["x1", "x2", "x3", "x4"])
    X = design_matrix("~ x1 + x2 + x3 + x4", data)
    b = np.array([1., 1e16, -1e16, 0., 0.])

    def cancellation(X, b):
        z = X @ b
        unit = 1 + 0 * z
        return dict(v=np.sum(np.exp(z)), H=X.T @ (unit[:, None] * X))

    step = design_prepare(cancellation, X)
    assert step(b=b, outputs="v")["v"] == step(b=b)["v"]


def test_reject_stale_source_and_scalar_sum(monkeypatch):
    import inspect

    def scalar(X, b):
        eta = X @ b
        return dict(loss=np.sum(1), score=X.T @ eta)

    with pytest.raises(ValueError):
        design_prepare(scalar, np.eye(3))

    # Simulate editing the function body after import.
    source = inspect.getsource(logit).replace("q = expit(-eta)", "q = expit(eta)")
    monkeypatch.setattr(inspect, "getsource", lambda fun: source)
    with pytest.raises(ValueError, match="source does not match"):
        design_prepare(logit, np.eye(3), fixed={"y": np.ones(3)}, rows=("offset", "a"))


def test_one_exponential_logistic_mask():
    def shared(X, b, y):
        eta = X @ b
        neg = eta < 0
        base = (1 - neg) - y
        t = np.exp(-np.abs(eta))
        inv = 1 / (1 + t)
        tail = t * inv
        u = base - (1 - 2 * neg) * tail
        w = tail * inv
        return dict(value=np.sum(np.log1p(t) + base * eta), gradient=X.T @ u,
                    hessian=X.T @ (w[:, None] * X))

    M = np.ones((1, 1))
    step = design_prepare(shared, M, rows=("y",))
    for eta in (-40., 0., 40.):
        b = np.array([eta])
        y = np.array([float(eta > 0)])
        got = step(b=b, y=y)
        for k, expected in shared(M, b, y).items():
            np.testing.assert_allclose(got[k], expected, rtol=1e-13, atol=0)
        g = step(b=b, y=y, outputs="gradient")["gradient"]
        np.testing.assert_allclose(g, (1 - 2 * y) * expit(-abs(b)), rtol=1e-13, atol=0)


def test_reject_non_numeric_masks():
    def logical(X, b):
        neg = X @ b < 0
        return dict(value=np.sum(neg + neg))

    def chained(X, b):
        return dict(value=np.sum(1.0 * (0 < X @ b < 1)))

    for fun in (logical, chained):
        with pytest.raises(ValueError):
            design_prepare(fun, np.ones((1, 1)))


def test_owned_rows_compile_two_functions_after_caller_mutation(monkeypatch):
    from XtX import _prepared

    X = np.asfortranarray([[1., -2.], [1., 0.], [1., 1.]])
    y = np.array([0., 1., 0.])
    b, offset, a = np.array([.3, -.2]), np.arange(3.) / 10, np.array([1., 0., 2.])
    expected = logit(X, b, y, offset, a), poisson(X, y, offset, b)
    owned = design_own(X, fixed={"y": y})
    assert not hasattr(owned, "designs") and not hasattr(owned, "fixed")
    with pytest.raises(TypeError, match="local"):
        design_own(owned)
    X[:] = np.nan
    y[:] = 10.
    monkeypatch.setattr(_prepared, "_snapshot", lambda x: pytest.fail("repeated design snapshot"))
    monkeypatch.setattr(_prepared, "_freeze", lambda x: pytest.fail("repeated fixed snapshot"))
    logistic = design_prepare(logit, owned, rows=["offset", "a"])
    counts = design_compile(poisson, fixed="y", coefficients="beta", rows=["offset"]).bind(owned)
    actual = logistic(b=b, offset=offset, a=a), counts(beta=b, offset=offset)
    for result, reference in zip(actual, expected):
        assert list(result) == list(reference)
        for name in reference:
            np.testing.assert_allclose(result[name], reference[name], rtol=1e-12, atol=1e-14)


def test_explicit_snapshot_reuses_immutable_design_columns(monkeypatch):
    from XtX import _core

    def total(X, b):
        return dict(value=np.sum(X @ b))

    X = XtX.from_blocks([dict(names=["a", "b"], values=[[1., 2.], [3., 4.]])], n=2)
    assert X._owns_storage() and X.structured
    first = design_prepare(total, X)

    def unexpected(*args):
        pytest.fail("copied immutable storage")

    for name in ("Design", "prepare_dense"):
        monkeypatch.setattr(_core, name, unexpected)
    owned = design_own(X)
    a = X._structure.terms[0].components[0].values
    assert type(a.base) is bytes
    with pytest.raises(ValueError):
        a[:] = 0.
    with pytest.raises(ValueError):
        a.setflags(write=True)
    assert design_prepare(total, owned)(b=[1., 1.])["value"] == first(b=[1., 1.])["value"] == 10.


def test_owned_rows_validate_fixed_shape_and_binding_names():
    X = np.ones((3, 2))
    y = np.zeros(3)
    with pytest.raises(ValueError):
        design_own(X, fixed={"y": y[:-1]})
    owned = design_own(X, fixed={"y": y})
    with pytest.raises(ValueError):
        design_prepare(logit, owned, rows=["offset", "a", "y"])
    with pytest.raises(ValueError, match="replace"):
        design_prepare(logit, owned, fixed={"y": y}, rows=["offset", "a"])
    with pytest.raises(ValueError, match="same number"):
        design_own({"X": X, "Z": X[:1]})
    with pytest.raises(ValueError, match="distinct"):
        design_own(X, fixed={"X": y})


def test_owned_grouped_scores_and_extra_fixed_inputs(monkeypatch):
    from XtX import _prepared

    def scores(X, Z, y, w):
        return dict(s=X.T @ (y * w), t=Z.T @ y)

    def finish(s, t):
        return dict(product=s.T @ t)

    x = np.array([2., 1., 4.])
    X = XtX.from_blocks([dict(names=["1"]), dict(names=["a", "b"], codes=[0, 1, 0], values=[x])], n=3)
    Z = np.eye(3, 2)
    y, w = np.array([1., -2., 3.]), np.array([4., 5., 6.])
    by = np.array([1, 0, 1])
    pieces = [scores(np.asarray(X)[g], Z[g], y[g], w[g]) for g in (by == 0, by == 1)]
    s, t = (np.stack([part[key] for part in pieces]) for key in ("s", "t"))
    owned = design_own({"Z": Z, "X": X}, fixed={"y": y})
    x[:] = Z[:] = y[:] = np.nan
    monkeypatch.setattr(_prepared, "_snapshot", lambda x: pytest.fail("repeated design snapshot"))
    raw = design_prepare(scores, owned, coefficients=None, by=by, fixed={"w": w})
    plan = design_compile(scores, designs=("X", "Z"), coefficients=None, fixed=("w", "y"))
    final = plan.bind(owned, fixed={"w": w}, by=by, then=finish)
    w[:] = np.nan
    np.testing.assert_array_equal(raw()["s"], s)
    np.testing.assert_array_equal(raw()["t"], t)
    np.testing.assert_array_equal(final()["product"], s.T @ t)


def test_unnamed_owned_matrix_follows_compiled_name():
    def gram(Z):
        return dict(G=Z.T @ Z)

    plan = design_compile(gram, designs="Z", coefficients=None)
    np.testing.assert_array_equal(plan.bind(design_own(np.eye(2)))()["G"], np.eye(2))
    with pytest.raises(ValueError, match="declared"):
        plan.bind(design_own({"X": np.eye(2)}))


def test_repeated_estimand_shares_work_across_selected_outputs():
    def named(X, b):
        eta = X @ b
        p = expit(eta + .25)
        w = p * (1 - p)
        return dict(total=np.sum(p), score=X.T @ p, gram=X.T @ (w[:, None] * X))

    def repeated(X, b):
        eta = X @ b
        w = expit(eta + .25) * (1 - expit(eta + .25))
        return dict(total=np.sum(expit(eta + .25)), score=X.T @ expit(eta + .25),
                    gram=X.T @ (w[:, None] * X))

    np.testing.assert_array_equal(design_compile(repeated).program.ops, design_compile(named).program.ops)
    X = np.column_stack([np.ones(17), np.linspace(-4, 4, 17)])
    D, b = XtX.from_array(X), np.array([.3, -.8])
    expected = named(X, b)
    for fun in (named, repeated):
        dense = fun(X, b)
        ordinary = fun(D, b)
        for key, value in expected.items():
            np.testing.assert_allclose(dense[key], value)
            np.testing.assert_allclose(ordinary[key], value, rtol=1e-12, atol=1e-14)
        step = design_prepare(fun, D)
        for count in (1, 2, 3):
            for keys in combinations(reversed(expected), count):
                actual = step(b=b, outputs=keys)
                assert tuple(actual) == keys
                for key in keys:
                    np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-14)


def moments(X, b, y, w):
    e = y - X @ b
    return dict(loss=np.sum(w * e * e), score=X.T @ (w * e), gram=X.T @ (w[:, None] * X))


@pytest.fixture(scope="module")
def moments_plan():
    return design_compile(moments, fixed=("y",), rows=("w",))


@pytest.mark.parametrize("remote", [False, True])
def test_rebind_grouped_moments_and_products(remote, moments_plan):
    def finish(loss, score):
        return dict(G=score.T @ score, H=score.T @ loss, K=loss.T @ score, L=loss.T @ loss)

    def invalid(gram):
        return dict(G=gram.T @ gram)

    def weighted(score):
        w = 2.
        return dict(G=score.T @ (w[:, None] * score))

    plan = moments_plan
    b = np.array([.25, -.5])
    for n in (7, 10):
        i = np.arange(1, n + 1)
        x, y, w = (i - n) / 4, i % 3 + .5, (i % 5 - 2) / 2
        cluster = np.resize([9, -2, 9, 3], n)
        M = np.column_stack((np.ones(n), x))
        d = pd.DataFrame(dict(x=x, y=y, w=w, cluster=cluster))
        X = design_matrix("~ x", d)
        with pytest.raises(ValueError):
            plan.bind(X, fixed={"y": y}, by=cluster[:-1])
        with pytest.raises(ValueError):
            plan.bind(X, fixed={"y": y}, by=np.where(i == 1, np.nan, cluster))
        if remote:
            con = pytest.importorskip("duckdb").connect()
            con.execute("SET threads = 1")
            con.register("observations", d)
            X = design_matrix("~ x", con, table="observations")
            with pytest.raises(TypeError, match="local"):
                design_own(X)
        try:
            fixed = {"y": "y" if remote else y}
            weight = "w" if remote else w
            plain = plan.bind(X, fixed=fixed)
            expected = moments(M, b, y, w)
            got = plain(b=b, w=weight)
            assert list(got) == list(expected)
            for name, value in expected.items():
                np.testing.assert_allclose(got[name], value, atol=1e-12)
            with pytest.raises(ValueError, match="group"):
                plan.bind(X, fixed=fixed, then=finish)

            # Split dense matrices first. Stack results with groups on axis zero.
            keys = np.unique(cluster)
            pieces = [moments(M[take], b, y[take], w[take]) for take in (cluster == k for k in keys)]
            ref = {name: np.stack([z[name] for z in pieces]) for name in expected}
            step = plan.bind(X, fixed=fixed, by="cluster" if remote else cluster)
            for outputs in (None, ("gram", "loss")):
                got = step(b=b, w=weight, outputs=outputs)
                assert list(got) == ["keys", *(outputs or ref)]
                np.testing.assert_array_equal(got["keys"], keys)
                for name in outputs or ref:
                    assert got[name].shape == ref[name].shape
                    np.testing.assert_allclose(got[name], ref[name], atol=1e-12)
            by = "cluster" if remote else cluster
            final = plan.bind(X, fixed=fixed, by=by, then=finish)
            products = finish(ref["loss"][:, None], ref["score"])
            for outputs in (None, ("K", "G", "H"), ("L",)):
                got = final(b=b, w=weight, outputs=outputs)
                assert list(got) == list(outputs or products)
                for name in got:
                    assert got[name].shape == products[name].shape
                    np.testing.assert_allclose(got[name], products[name], atol=1e-12)
            with pytest.raises(ValueError):
                final(b=b, w=weight, outputs="score")
            for bad in (invalid, weighted):
                with pytest.raises(ValueError):
                    plan.bind(X, fixed=fixed, by=by, then=bad)
        finally:
            if remote:
                con.close()


def test_gaussian_location_log_scale_finite_differences():
    from scipy.stats import norm

    def location_scale(X1, X2, b1, b2, y):
        mu = X1 @ b1
        s = X2 @ b2
        e = y - mu
        prec = np.exp(-2 * s)
        u = e * prec
        q = e * u
        w = -2 * u
        return dict(value=np.sum(-0.9189385332046727 - s - 0.5 * q),
                    score1=X1.T @ u, score2=X2.T @ (q - 1),
                    H11=X1.T @ ((-prec)[:, None] * X1), H12=X1.T @ (w[:, None] * X2),
                    H22=X2.T @ ((-2 * q)[:, None] * X2))

    x = np.linspace(-1, 1, 13)
    A = np.column_stack((np.ones_like(x), x, x * x))
    B = np.column_stack((np.ones_like(x), np.cos(2 * x)))
    y = np.sin(3 * x) + 0.2 * x
    theta = np.array([0.1, 0.4, -0.3, -0.2, 0.15])

    # Differentiate the independent dense log density for both derivatives.
    def ll(t):
        return norm.logpdf(y, loc=A @ t[:3], scale=np.exp(B @ t[3:])).sum()

    plan = design_compile(location_scale, designs=("X1", "X2"), coefficients=("b1", "b2"), fixed="y")
    step = plan.bind(dict(X1=XtX.from_array(A), X2=XtX.from_array(B)), fixed={"y": y})
    z = step(b1=theta[:3], b2=theta[3:])
    np.testing.assert_allclose(z["value"], ll(theta), rtol=1e-12)
    assert z["H12"].shape == (3, 2)
    score = np.r_[z["score1"], z["score2"]]
    H = np.block([[z["H11"], z["H12"]], [z["H12"].T, z["H22"]]])
    directions = np.eye(theta.size)
    g = np.array([(ll(theta + d) - ll(theta - d)) / 2e-5 for d in 1e-5 * directions])
    expected = np.array([[(ll(theta + u + v) - ll(theta + u - v)
                           - ll(theta - u + v) + ll(theta - u - v)) / (4 * (2e-4)**2)
                          for v in 2e-4 * directions] for u in 2e-4 * directions])
    np.testing.assert_allclose(score, g, rtol=0, atol=1e-7)
    np.testing.assert_allclose(H, expected, rtol=0, atol=3e-6)


@pytest.mark.parametrize("remote", [False, True])
def test_selected_products_only_evaluate_required_group_tables(remote):
    def scores(X, Z, y):
        return dict(first=X.T @ y, other=Z.T @ y, bad=X.T @ np.sqrt(y),
                    square=X.T @ X, rectangle=X.T @ Z)

    def finish(bad, other, first):
        return dict(unused=bad.T @ bad, forward=first.T @ other, reverse=other.T @ first)

    frame = pd.DataFrame(dict(x=[-1., 2., 3., 0.], z=[3., -1., 2., 1.],
                              y=[-2., 1., 3., -1.], g=[2, 1, 2, 1]))
    A = np.column_stack((np.ones(len(frame)), frame.x))
    B = np.column_stack((A, frame.z))
    y = frame.y.to_numpy()
    G = np.column_stack((frame.g == 1, frame.g == 2)).astype(float)
    groups = G.T @ (y[:, None] * A)
    expected = groups.T @ (G.T @ (y[:, None] * B))
    if remote:
        con = pytest.importorskip("duckdb").connect()
        con.execute("SET threads = 1")
        con.register("observations", frame)
    try:
        designs = (dict(X=design_matrix("~ x", con, table="observations"),
                        Z=design_matrix("~ x + z", con, table="observations")) if remote
                   else dict(X=A, Z=B))
        fixed = {"y": "y" if remote else y}
        plain = design_prepare(scores, designs, fixed=fixed, coefficients=None)
        got = plain(outputs=["rectangle", "square"])
        np.testing.assert_array_equal(got["rectangle"], A.T @ B)
        np.testing.assert_array_equal(got["square"], A.T @ A)
        final = design_prepare(scores, designs, fixed=fixed, coefficients=None,
                        by="g" if remote else frame.g, then=finish)
        got = final(outputs=["reverse", "forward"])
        assert list(got) == ["reverse", "forward"]
        np.testing.assert_array_equal(got["forward"], expected)
        np.testing.assert_array_equal(got["reverse"], expected.T)
        if not remote:
            with pytest.raises(ValueError):
                final(outputs="unused")
    finally:
        if remote:
            con.close()


@pytest.mark.parametrize("blocks", [False, True])
def test_rebinding_borrowed_storage_reads_current_values(blocks):
    def total(X, b):
        return dict(value=np.sum(X @ b))

    x = np.array([1., 2., 3.])
    X = (XtX.from_blocks([dict(names=["x"], values=[x])], n=3)
         if blocks else XtX.from_array(x[:, None]))
    plan = design_compile(total)
    before = plan.bind(X)
    x[:] *= 2
    after = plan.bind(X)
    assert before(b=[1.])["value"] == 6.
    assert after(b=[1.])["value"] == 12.


def test_duckdb_group_cancellation():
    def scores(X, y):
        return dict(score=X.T @ y, total=np.sum(y))

    def products(score):
        return dict(meat=score.T @ score)

    con = pytest.importorskip("duckdb").connect()
    try:
        con.execute("SET threads = 1")
        d = pd.DataFrame(dict(x=np.ones(6), g=[1, 1, 1, 2, 2, 2],
                              y=[1e16, 1., -1e16, -1e16, .25, 1e16]))
        con.register("obs", d)
        D = design_matrix("~ 0 + x", con, table="obs")
        grouped = design_prepare(scores, D, fixed={"y": "y"}, coefficients=None, by="g")
        np.testing.assert_array_equal(grouped()["score"], [[1.], [.25]])
        np.testing.assert_array_equal(grouped(outputs="total")["total"], [1., .25])
        step = design_prepare(scores, D, fixed={"y": "y"}, coefficients=None, by="g", then=products)
        start = len(D._log)
        np.testing.assert_array_equal(step()["meat"], [[1.0625]])
        assert len(D._log) == start + 1
    finally:
        con.close()


@pytest.mark.parametrize("formula", ["~ x + f + g", "~ 0 + f + x + g", "~ x * f + g"])
def test_mapped_columns_signed_products(formula):
    def products(X, w):
        return dict(score=X.T @ w, gram=X.T @ (w[:, None] * X))

    i = np.arange(4099)
    data = pd.DataFrame(dict(x=i % 5 - 2., f=(i % 11).astype(str), g=(i % 7).astype(str)))
    X = design_matrix(formula, data)
    M = np.asarray(X)
    w = (i % 9 - 4.).astype(float)
    step = design_prepare(products, X, rows=("w",), coefficients=None)
    out = step(w=w)
    np.testing.assert_array_equal(out["score"], M.T @ w)
    np.testing.assert_array_equal(out["gram"], M.T @ (w[:, None] * M))
    np.testing.assert_array_equal(out["gram"], step(w=w, outputs="gram")["gram"])


def test_owned_factors_share_the_validated_core(monkeypatch):
    from XtX import _core

    def total(X, b):
        return dict(value=np.sum(X @ b))

    frame = pd.DataFrame({"f": pd.Categorical(list("abb"))})
    X = design_matrix("~ 0 + f", frame)
    assert X._owns_storage() and X.structured

    def unexpected(*args):
        pytest.fail("recreated owned storage")

    monkeypatch.setattr(_core, "Design", unexpected)
    step = design_prepare(total, X)
    captured = design_prepare(total, design_own(X))
    frame["f"] = "a"
    del X
    assert step(b=[1., 2.])["value"] == captured(b=[1., 2.])["value"] == 5.


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52 or np.finfo(np.longdouble).maxexp <= 1024,
                    reason="requires extended precision and range")
def test_packed_cells_preserve_cancellation_and_range():
    def products(X, w):
        return dict(g=X.T @ w, H=X.T @ (w[:, None] * X))

    X = design_matrix("~ 0 + f", pd.DataFrame({"f": pd.Categorical(list("aaabbb"))}))
    step = design_prepare(products, X, rows="w", coefficients=None)
    top = np.finfo(float).max
    out = step(w=np.array([1e16, 1., -1e16, top, top, -top]))
    np.testing.assert_array_equal(out["g"], [1., top])
    np.testing.assert_array_equal(out["H"], np.diag([1., top]))


def test_packed_rectangular_outputs_and_offsets():
    def products(X, Z, w):
        return dict(xx=X.T @ (w[:, None] * X), xz=X.T @ (w[:, None] * Z),
                    g=Z.T @ w, zx=Z.T @ (w[:, None] * X), total=np.sum(w))

    i = np.arange(4099)
    data = pd.DataFrame(dict(x=i % 5 - 2., f=(i % 11).astype(str), g=(i % 7).astype(str)))
    X = design_matrix("~ x * f", data)
    Z = design_matrix("~ 0 + g", data)
    w = (i % 9 - 4.).astype(float)
    step = design_compile(products, designs=("X", "Z"), rows="w", coefficients=None).bind({"X": X, "Z": Z})
    expected = products(np.asarray(X), np.asarray(Z), w)
    for keys in (tuple(expected), ("zx", "xx", "g"), ("total", "xz")):
        got = step(w=w, outputs=keys)
        for key in keys:
            np.testing.assert_array_equal(got[key], expected[key])


def test_factor_score_survives_mixed_layout_and_overflow_retry():
    def products(X, Z, u, w):
        return dict(g=X.T @ u, H=X.T @ (w[:, None] * X), mixed=X.T @ (w[:, None] * Z))

    data = pd.DataFrame({"f": pd.Categorical(list("aaabbb"))})
    X = design_matrix("~ 0 + f", data)
    step = design_compile(products, designs=("X", "Z"), rows=("u", "w"), coefficients=None).bind(
        {"X": X, "Z": np.ones((6, 1))})
    u = np.array([1e20, 1., -1e20, 1., 1., 1.])
    kw = dict(u=u, w=np.ones(6))
    score = step(**kw, outputs="g")["g"]
    both = step(**kw, outputs=("mixed", "g"))
    np.testing.assert_array_equal(both["mixed"], [[3.], [3.]])
    np.testing.assert_array_equal(both["g"], score)
    if np.finfo(np.longdouble).maxexp > 1024:
        top = np.finfo(float).max
        kw["w"] = np.array([top, top, -top, 1., 1., 1.])
        for names in (("g", "H"), ("H", "g", "mixed")):
            out = step(**kw, outputs=names)
            np.testing.assert_array_equal(out["g"], score)
            np.testing.assert_array_equal(out["H"], np.diag([top, 3.]))


def test_nonfinite_checks_require_a_live_propagating_consumer():
    def masked(X, y):
        z = y * 2 + 1
        return dict(bounded=np.sum(expit(z)), g=X.T @ (z - y), safe=np.sum(expit(y)))

    X = design_matrix("~ f", pd.DataFrame({"f": pd.Categorical(list("aabb"))}))
    step = design_prepare(masked, X, coefficients=None, rows="y")
    y = np.full(4, np.finfo(float).max)
    assert step(y=y, outputs="safe")["safe"] == 4.
    for keys in ("bounded", "g", ("bounded", "g")):
        with pytest.raises(ValueError):
            step(y=y, outputs=keys)


def test_factor_product_precision_is_independent_of_output_selection():
    def products(X, b, u, w):
        z = X @ b
        return dict(g=X.T @ (z + u), H=X.T @ ((z + w)[:, None] * X))

    # The first product is exactly 1 - 2**-54. Rounding it to double
    # before adding -1 loses the result, which its bound allows.
    d = pd.DataFrame({"f": pd.Categorical(list("aaabbb")), "x": [1 - 2.**-27] + [1.] * 5})
    X = design_matrix("~ 0 + f + x", d)
    A = np.asarray(X)
    step = design_prepare(products, X, rows=("u", "w"))
    u = np.array([1 + 2.**-27, -1., 0., 0., 0., 0.])
    b = np.zeros(3)
    score = step(b=b, u=u, w=u, outputs="g")["g"]
    assert_sums(score, A, u, c=[EXACT, EXACT, NUMERIC])
    for w in (u, np.ones(6)):
        both = step(b=b, u=u, w=w)
        np.testing.assert_array_equal(both["g"], score)
        np.testing.assert_array_equal(both["H"], step(b=b, u=u, w=w, outputs="H")["H"])
    signed = step(b=b, u=u, w=u)
    assert_sums(signed["H"], A, A, u, c=[[EXACT, EXACT, LEVEL], [EXACT, EXACT, LEVEL], [LEVEL, LEVEL, NUMERIC]])


@pytest.mark.parametrize("threads", [1, 4])
def test_factor_margins_with_cancelling_weights(threads):
    def products(X, Z, u, w):
        return dict(score=X.T @ u, gram=X.T @ (u[:, None] * X),
                    xz=X.T @ (w[:, None] * Z), zx=Z.T @ (w[:, None] * X))

    previous = XtX.options(threads=threads)
    try:
        n = 131072
        i = np.arange(1, n + 1)
        x = i % 5 - 2.
        x[:5] = 1
        d = pd.DataFrame(dict(x=x, f=pd.Categorical(np.resize(list("abcac"), n)),
                              g=pd.Categorical(i % 7)))
        X = design_matrix("~ x + f + g", d)
        Z = design_matrix("~ g + x * f", d)
        plan = design_compile(products, designs=("X", "Z"), rows=("u", "w"), coefficients=None)
        step = plan.bind({"X": X, "Z": Z})
        w = i % 9 - 4.
        expected = products(np.asarray(X), np.asarray(Z), w, w)
        got = step(u=w, w=w)
        for k in expected:
            np.testing.assert_array_equal(got[k], expected[k])

        # The rounded level totals alone cannot recover the intercept. In the
        # Gram matrix it belongs to the numeric block, and has its bound.
        A = np.asarray(X)
        u = np.zeros(n)
        u[[0, 3, -1]] = [2.**20, 2.**-34, -2.**20]
        out = step(u=u, w=u)
        for k in ("score", "xz", "zx"):
            assert out[k].flat[0] == 2.**-34
        assert_sums(out["gram"][:2, :2], A[:, :2], A[:, :2], u)

        # Extreme weights of the other products must leave both
        # rectangular products untouched.
        u.fill(0)
        u[:5] = [1e40, 1., -1e40, 1e20, -1e20]
        wide = step(u=u, w=w)
        assert_sums(wide["score"][:2], A[:, :2], u, c=[EXACT, NUMERIC])
        assert_sums(wide["gram"][:2, 0], A[:, :2], A[:, 0], u)
        for k in ("xz", "zx"):
            np.testing.assert_array_equal(wide[k], got[k])
        np.testing.assert_array_equal(wide["gram"], step(u=u, w=w, outputs="gram")["gram"])

        # The extremes in a numeric column.
        d["x"] = u
        step = plan.bind({"X": design_matrix("~ x + f", d), "Z": Z})
        z = step(u=np.ones(n), w=w, outputs=("score", "gram"))
        for cell in (z["score"][1], z["gram"][0, 1]):
            assert_sums(cell, np.ones(n), u)
    finally:
        XtX.options(**previous)


def test_borrow_dense_weights_only_during_each_call():
    def products(X, w):
        return dict(plain=X.T @ X, direct=X.T @ (w[:, None] * X),
                    shifted=X.T @ ((w + 1)[:, None] * X), score=X.T @ w)

    i = np.arange(4099)
    ref = np.column_stack([np.ones(i.size), i % 9 - 4, i % 5])
    source = ref.copy(order="F")
    step = design_prepare(products, source, rows="w", coefficients=None)
    source[:] = np.nan
    w = (i % 7 - 3.).astype(float)
    for shift in (0., 7.):
        w += shift
        expected = products(ref, w)
        for outputs in (("plain", "direct"), tuple(expected), ("score", "shifted")):
            got = step(w=w, outputs=outputs)
            for key in outputs:
                np.testing.assert_array_equal(got[key], expected[key])

    # A certified design says nothing about the range of the weights.
    if np.finfo(np.longdouble).maxexp <= 1024:
        return
    large = design_prepare(products, np.array([[2.], [2.], [1.]]), rows="w", coefficients=None)
    top = np.finfo(float).max
    got = large(w=np.array([top, -top, 1.]), outputs=("plain", "direct"))
    np.testing.assert_array_equal(got["direct"], [[1.]])


def _masked_ratio(X, a, d):
    q = a / d
    return dict(score=X.T @ a, negative=np.sum(1. * (q < 0)))


def test_live_ratio_before_comparison():
    step = design_prepare(_masked_ratio, np.ones((2, 1)), coefficients=None, rows=("a", "d"))
    # Division can hide an infinite divisor. Comparison can hide a bad quotient.
    for num, den in ((1., np.inf), (1., -np.inf), (1., np.nan), (1., 0.), (-1., 0.), (0., 0.)):
        a, d = np.array([1., num]), np.array([1., den])
        np.testing.assert_array_equal(step(a=a, d=d, outputs="score")["score"], [1. + num])
        for keys in ("negative", ("score", "negative")):
            with pytest.raises(ValueError, match="non-finite"):
                step(a=a, d=d, outputs=keys)
    assert step(a=np.ones(2), d=np.array([1., -1.]))["negative"] == 1.


def test_duckdb_live_ratio_before_comparison():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("SET threads = 1")
        con.execute("CREATE TABLE obs AS SELECT 1.0::DOUBLE x, 1.0::DOUBLE a, 0.0::DOUBLE d")
        X = design_matrix("~ 0 + x", con, table="obs")
        step = design_prepare(_masked_ratio, X, coefficients=None, fixed={"a": "a", "d": "d"})
        np.testing.assert_array_equal(step(outputs="score")["score"], [1.])
        for keys in ("negative", ("score", "negative")):
            with pytest.raises(duckdb.Error, match="Non-finite prepared row expression"):
                step(outputs=keys)
