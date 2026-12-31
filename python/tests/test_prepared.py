"""Contracts for the private in-memory reduction experiment."""

from decimal import Decimal, localcontext
from itertools import combinations
from types import FunctionType

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import XtX
from XtX._prepared import prepare
from _frames import design_matrix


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
    step = prepare(products, D, coefficients=None, rows=["w", "y"])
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
        prepare(products, D, rows=["w", "y"])

    fixed = prepare(products, D, coefficients=None, fixed={"y": y, "w": w})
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
    step = prepare(logit, D, fixed={"y": y}, coefficients=["b"], rows=["offset", "a"])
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
    step = prepare(logit, X, fixed={"y": response}, rows=["offset", "a"])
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

    step = prepare(literal, np.ones((1, 1)))
    np.testing.assert_array_equal(step(b=np.array([40.]))["H"], [[0.]])


def test_poisson_rebind_and_ownership(design):
    D, X = design
    rng = np.random.default_rng(7)
    y = rng.poisson(1.5, len(X)).astype(float)
    fixed = y.copy()
    b, offset = np.zeros(X.shape[1]), np.zeros(len(X))
    step = prepare(poisson, D, fixed={"y": fixed}, coefficients="beta", rows=["offset"])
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

    step = prepare(signed, X)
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

    step = prepare(trial, np.ones((3, 1)), rows=["z"])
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
    np.testing.assert_allclose(prepare(transform, X)(b=np.ones(1))["score"], X.T @ r)


def test_only_source_defined_functions():
    X = np.ones((3, 2))
    for invalid in ("def f(X, b): return dict(value=np.sum(X @ b))", lambda X, b: dict(value=np.sum(X @ b))):
        with pytest.raises(ValueError, match="source-defined"):
            prepare(invalid, X)

    def unavailable(X, b):
        return dict(value=np.sum(X @ b))

    missing = FunctionType(unavailable.__code__.replace(co_filename="<no-source>"), globals())
    with pytest.raises(ValueError, match="source"):
        prepare(missing, X)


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
            prepare(fun, np.ones((3, 2)))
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
            prepare(shadowed, np.ones((3, 2)))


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

    for fun in (invalid_unused_product, rounded_integer, rebound, indexing, reduced_operand, repeated_reduction, wrong_domain, nonfinite_literal):
        with pytest.raises(ValueError):
            prepare(fun, np.ones((3, 2)))


def test_input_output_names_and_shapes():
    X = np.ones((3, 2))
    y, offset, b = np.zeros(3), np.zeros(3), np.ones(2)
    for rows in ([], ["other"], ["offset", "y"], ["offset", "offset"], ["offset", "beta"], ["offset", "outputs"]):
        with pytest.raises(ValueError):
            prepare(poisson, X, fixed={"y": y}, coefficients="beta", rows=rows)
    with pytest.raises(ValueError):
        prepare(poisson, X, fixed={"y": y[:-1]}, coefficients="beta", rows=["offset"])
    step = prepare(poisson, X, fixed={"y": y}, coefficients="beta", rows=["offset"])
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

    dynamic = prepare(products, X, rows=["z"])
    fixed = prepare(products, X, fixed={"z": z})
    for result in (dynamic(b=b, z=z), fixed(b=b)):
        assert result["value"] == 16.
        np.testing.assert_array_equal(result["gradient"], [2., 6.])
        assert result["gradient"].dtype == np.float64


def test_dormant_masked_operands_are_validated_without_conversion():
    def products(X, b, z):
        eta = X @ b
        return dict(value=np.sum(eta), gradient=X.T @ z)

    X = np.ones((3, 1))
    step = prepare(products, X, rows="z")

    class Dormant(np.ma.MaskedArray):
        def astype(self, *args, **kwargs):
            raise AssertionError("dormant operand converted")

    z = np.ma.array([2, 3, 4], mask=[False, True, False])
    assert step(b=[1], z=z.view(Dormant), outputs="value") == {"value": 3.}
    frozen = prepare(products, X, fixed={"z": z.view(Dormant)})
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
    fixed = prepare(products, X, fixed={"z": z})
    z.mask[:] = False
    with pytest.raises(ValueError, match="non-finite"):
        fixed(b=[1])
    np.testing.assert_array_equal(step(b=[1], z=z)["gradient"], [9.])


def test_mixed_product_bands_and_shared_sum():
    def mixed(X, b, y):
        eta = X @ b
        v = y + eta
        return dict(f=np.sum(v), g=X.T @ v, H=X.T @ (v[:, None] * X))

    # Include a signed value, the least subnormal and the boundary between bands.
    y = np.array([1., -1e-180, 1e-305, 2.**-1074, 2.**-768])
    data = pd.DataFrame({"f": pd.Categorical(list("abcde"))})
    for X in (np.eye(5), design_matrix("~ 0 + f", data)):
        step = prepare(mixed, X, rows="y")
        out = step(b=np.zeros(5), y=y)
        assert out["f"] == 1.
        np.testing.assert_array_equal(out["g"], y)
        np.testing.assert_allclose(out["H"], np.diag(y), rtol=8 * np.finfo(float).eps, atol=0)
        with pytest.raises(ValueError):
            step(b=np.zeros(5), y=y * 1e101)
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
    step = prepare(total, X, fixed={"a": a})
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

    step = prepare(cancellation, X)
    assert step(b=b, outputs="v")["v"] == step(b=b)["v"]


def test_reject_stale_source_and_scalar_sum(monkeypatch):
    import inspect

    def scalar(X, b):
        eta = X @ b
        return dict(loss=np.sum(1), score=X.T @ eta)

    with pytest.raises(ValueError, match="row vector"):
        prepare(scalar, np.eye(3))

    # Simulate editing the function body after import.
    source = inspect.getsource(logit).replace("q = expit(-eta)", "q = expit(eta)")
    monkeypatch.setattr(inspect, "getsource", lambda fun: source)
    with pytest.raises(ValueError, match="source does not match"):
        prepare(logit, np.eye(3), fixed={"y": np.ones(3)}, rows=("offset", "a"))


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
    step = prepare(shared, M, rows=("y",))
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
            prepare(fun, np.ones((1, 1)))


def test_owned_rows_compile_two_functions_after_caller_mutation(monkeypatch):
    from XtX import _prepared

    X = np.asfortranarray([[1., -2.], [1., 0.], [1., 1.]])
    y = np.array([0., 1., 0.])
    b, offset, a = np.array([.3, -.2]), np.arange(3.) / 10, np.array([1., 0., 2.])
    expected = logit(X, b, y, offset, a), poisson(X, y, offset, b)
    compile_step = _prepared._own_rows(X, fixed={"y": y})
    X[:] = np.nan
    y[:] = 10.
    monkeypatch.setattr(_prepared, "_snapshot", lambda x: pytest.fail("repeated design snapshot"))
    logistic = compile_step(logit, rows=["offset", "a"])
    counts = compile_step(poisson, coefficients="beta", rows=["offset"])
    actual = logistic(b=b, offset=offset, a=a), counts(beta=b, offset=offset)
    for result, reference in zip(actual, expected):
        assert list(result) == list(reference)
        for name in reference:
            np.testing.assert_allclose(result[name], reference[name], rtol=1e-12, atol=1e-14)


def test_owned_rows_validate_fixed_shape_and_binding_names():
    from XtX._prepared import _own_rows

    X = np.ones((3, 2))
    with pytest.raises(ValueError):
        _own_rows(X, fixed={"y": np.zeros(2)})
    compile_step = _own_rows(X, fixed={"y": np.zeros(3)})
    with pytest.raises(ValueError):
        compile_step(logit, rows=["offset", "a", "y"])


def test_repeated_estimand_shares_work_across_selected_outputs():
    from XtX._prepared import _compile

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

    def sizes(fun):
        _, _, variants = _compile(fun, "b", ())
        return [len(ops) for ops, *_ in variants]

    assert sizes(repeated) == sizes(named)
    X = np.column_stack([np.ones(17), np.linspace(-4, 4, 17)])
    D, b = XtX.from_array(X), np.array([.3, -.8])
    expected = named(X, b)
    for fun in (named, repeated):
        dense = fun(X, b)
        with XtX.design_fuse() as fused:
            fused.output(**fun(D, b))
        for key, value in expected.items():
            np.testing.assert_allclose(dense[key], value)
            np.testing.assert_allclose(fused[key], value, rtol=1e-12, atol=1e-14)
        step = prepare(fun, D)
        for count in (1, 2, 3):
            for keys in combinations(reversed(expected), count):
                actual = step(b=b, outputs=keys)
                assert tuple(actual) == keys
                for key in keys:
                    np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-14)
