"""Private host interface for compiled row expressions."""

import numpy as np
import pytest
from scipy.special import expit

import XtX
from XtX._plan import KIND, RowProgram, rows


def run(d, columns, ops, *results):
    """Run named instructions and explicit (node, left, right, root, rank, logical) records."""
    code = np.array([(KIND[op] if isinstance(op, str) else op, a, b) for op, a, b in ops],
                    dtype=np.intc).reshape(-1, 3)
    program = RowProgram((-1,), tuple(-2 - i for i in range(len(columns))),
                         np.array(results, dtype=np.intc), code)
    outside = (d, *columns)
    return rows(program, lambda i: outside[-1 - i])


INPUT = ("input", 0, -1)
GRAM = (0, 0, 0, 0, 1, 0)
SCORE = (1, 0, -1, 0, 1, 0)
TOTAL = (2, -1, -1, 0, 1, 0)


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("kind", ["dense", "structured"])
def test_expression(kind):
    rng = np.random.default_rng(137)
    n = 70001
    x = rng.normal(size=(n, 3))
    if kind == "dense":
        d = XtX.from_array(x)
    else:
        model_matrix = pytest.importorskip("formulaic").model_matrix
        pd = pytest.importorskip("pandas")
        data = pd.DataFrame({"x": x[:, 0], "y": x[:, 1], "f": np.arange(n) % 3})
        d = model_matrix("~ x * C(f) + x:y", data, materializer=XtX.FormulaicMaterializer)
        x = np.asarray(d)
        assert d.structured
    beta = rng.normal(size=d.p) / 5
    y = rng.normal(size=n)
    # eta -> expit -> residual, curvature and residual sum of squares.
    ops = [("projection", 0, 0), ("expit", 0, -1), ("input", 1, -1), ("input", 2, -1),
           ("subtract", 2, 1), ("subtract", 3, 1), ("multiply", 1, 5), ("multiply", 4, 4)]
    values = run(d, [beta, y, 1.], ops, (0, 0, 0, 6, 1, 0), (1, 0, -1, 4, 1, 0), (2, -1, -1, 7, 1, 0))
    gram, rhs, total = values[0], values[1], values[2]
    p = expit(x @ beta)
    np.testing.assert_allclose(gram, x.T @ ((p * (1 - p))[:, None] * x), atol=1e-9)
    np.testing.assert_allclose(rhs, x.T @ (y - p), atol=1e-9)
    np.testing.assert_allclose(total, np.sum((y - p) ** 2))

    # No predictor, signed multipliers and optional outputs.
    for record, ref in ((GRAM, x.T @ (y[:, None] * x)), (SCORE, x.T @ y), (TOTAL, y.sum())):
        result = run(d, [y], [INPUT], record)
        assert list(result) == [record[0]]
        np.testing.assert_allclose(result[record[0]], ref, atol=1e-9)


def test_reject_invalid_programs_and_fallback():
    d = XtX.from_array(np.eye(3))
    for ops in [[], [INPUT] * 129, [("input", 1, -1)], [("add", 0, 0)],
                [("projection", -1, -1)], [(100, -1, -1)]]:
        assert run(d, [1.], ops, GRAM) is None
    for bad in [(0, 0, 0, 1, 1, 0), (0, 0, 1, 0, 1, 0), (0, -1, 0, 0, 1, 0)]:
        assert run(d, [1.], [INPUT], bad) is None
    assert run(d, [np.ones(2)], [INPUT], SCORE) is None
    assert run(d, [np.ones(2)], [("projection", 0, 0)], TOTAL) is None
    assert run(d * 2, [1.], [INPUT], GRAM) is None
    # The host packs strided columns before binding them.
    y = np.arange(6.)[::2]
    np.testing.assert_array_equal(run(d, [y], [INPUT], SCORE)[1], y)
    for x in (np.nan, np.inf):
        assert run(d, [x], [INPUT], SCORE) is None
        assert run(XtX.from_array(np.full((2, 2), x)), [1.], [INPUT], SCORE) is None
    # The common executor accepts extreme finite operands when the result fits.
    for x in (1e-300, 1e300):
        np.testing.assert_array_equal(run(d, [x], [INPUT], SCORE)[1], np.full(3, x))
        X = XtX.from_array(np.full((2, 2), x))
        np.testing.assert_array_equal(run(X, [1.], [INPUT], SCORE)[1], np.full(2, 2*x))
    # A later power of zero must not hide the invalid square root.
    ops = [INPUT, ("sqrt", 0, -1), ("input", 1, -1), ("power", 1, 2)]
    assert run(d, [-1., 0.], ops, (0, -1, -1, 3, 1, 0)) is None


def test_nonfinite_intermediates_cannot_be_masked():
    d = XtX.from_array(np.ones((7, 1)))
    # Overflow in a shared expression must trigger fallback even when the
    # requested result would be a finite comparison, reciprocal or sign.
    chain = [INPUT, ("multiply", 0, 0), ("absolute", 1, -1), ("input", 1, -1)]
    total = (2, -1, -1, 4, 1, 0)
    for op in [("less", 2, 3), ("divide", 3, 2), ("sign", 2, -1), ("expit", 2, -1)]:
        assert run(d, [1e200, 1.], chain + [op], total) is None
    # Also guard the branch that propagates the invalid value to a product.
    ops = chain + [("less", 2, 3), ("add", 2, 3)]
    assert run(d, [1e200, 1.], ops, (1, 0, -1, 5, 1, 0), total) is None


def test_graph_and_prepared_keep_projection_order_across_roots():
    pytest.importorskip("formulaic")
    from _frames import design_matrix
    from XtX import design_prepare

    def moments(X, b):
        w = np.exp(X @ b)
        return dict(score=X.T @ w, total=np.sum(w), gram=X.T @ (w[:, None] * X))

    pd = pytest.importorskip("pandas")
    data = pd.DataFrame(np.ones((30, 4)), columns=["x1", "x2", "x3", "x4"])
    D = design_matrix("~ x1 + x2 + x3 + x4", data)
    b = np.array([1., 1e16, -1e16, 0., 0.])
    expected = design_prepare(moments, D)(b=b)
    for full in (False, True):
        with XtX.design_fuse() as out:
            w = np.exp(D @ b)
            out.output(score=D.T @ w, total=w.sum())
            if full:
                out.output(gram=D.crossprod(weights=w))
            assert "tiled row expressions" in out.explain(out.outputs, analyze=True)["optimizations"]
        for key, result in out.items():
            np.testing.assert_allclose(result, expected[key], rtol=1e-14, atol=0)


def test_graph_preserves_subnormal_products_without_host_fallback():
    D = XtX.from_array(np.eye(2))
    b = np.array([0., -740.])
    with np.errstate(under="ignore"), XtX.design_fuse() as out:
        w = np.exp(D @ b)
        out.output(score=D.T @ w, gram=D.crossprod(weights=w))
        assert "tiled row expressions" in out.explain(out.outputs, analyze=True)["optimizations"]
        expected = np.exp(b)
    assert expected[1] > 0
    np.testing.assert_array_equal(out["score"], expected)
    np.testing.assert_array_equal(out["gram"], np.diag(expected))


def test_graph_preserves_host_errors_on_decline():
    D = XtX.from_array(np.ones((1, 1)))
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError):
        with XtX.design_fuse() as out:
            out.output(score=D.T @ np.log(expit(D @ np.array([-740.]))))
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        with XtX.design_fuse() as out:
            out.output(score=D.T @ np.sqrt(D @ np.array([-1.])))


def test_tiny_signed_products_preserve_cancellation():
    # In row order the two large terms cancel before the residual.
    x = np.array([[2.**319], [2.**320], [2.**320]])
    w = np.array([2.**-332, -2.**-334, 2.**-600])
    u = np.array([2.**-332, -2.**-333, 2.**-600])
    d = XtX.from_array(x)
    ops = [INPUT, ("input", 1, -1)]
    gram, total = (0, 0, 0, 1, 1, 0), (2, -1, -1, 1, 1, 0)
    for records in ((SCORE, gram), (SCORE,), (gram,)):
        result = run(d, [u, w], ops, *records, total)
        if SCORE in records:
            np.testing.assert_array_equal(result[1], [2.**-280])
        if gram in records:
            np.testing.assert_array_equal(result[0], [[2.**40]])
        assert result[2] == w.sum()


@pytest.mark.parametrize("threads", [1, 4])
def test_product_ranges_across_workers(threads):
    XtX.options(threads=threads)
    x = np.zeros((100001, 5))
    x[::25000] = np.eye(5)
    w = np.zeros(len(x))
    w[::25000] = [2.**-1074, 2.**-332, 2.**-500, 2.**332, -2.**-770]
    result = run(XtX.from_array(x), [w], [INPUT], SCORE, GRAM)
    np.testing.assert_array_equal(result[1], w[::25000])
    np.testing.assert_array_equal(result[0], np.diag(w[::25000]))


@pytest.mark.parametrize("kind", ["dense", "factor"])
@pytest.mark.parametrize("mask", range(1, 8))
def test_graph_tiles_exactly_the_requested_reductions(kind, mask):
    x = np.linspace(-1., 2., 37)
    if kind == "dense":
        D = XtX.from_array(np.column_stack([np.ones(len(x)), x]))
    else:
        pytest.importorskip("formulaic")
        pd = pytest.importorskip("pandas")
        from _frames import design_matrix

        D = design_matrix("~ x + f", pd.DataFrame({"x": x, "f": np.resize(["a", "b", "c"], len(x))}))
        assert D.structured
    X = np.asarray(D)
    b = np.linspace(-.2, .3, D.p)
    y = np.exp(X @ b)
    ref = dict(gram=X.T @ (y[:, None] * X), score=X.T @ y, total=np.sum(y))
    keys = [name for i, name in enumerate(ref) if mask & (1 << i)]
    with np.errstate(under="ignore"), XtX.design_fuse() as out:
        w = np.exp(D @ b)
        if "gram" in keys:
            out.output(gram=D.T @ (w[:, None] * D))
        if "score" in keys:
            out.output(score=D.T @ w)
        if "total" in keys:
            out.output(total=np.sum(w))
        steps = out._plan(out._state(out.outputs))[1]
        programs = [program for step, program in steps if step == "rows"]
        assert len(programs) == 1
        assert programs[0].outputs == tuple(out.outputs[key].number for key in keys)
        assert "tiled row expressions" in out.explain(out.outputs, analyze=True)["optimizations"]
    assert list(out) == keys
    for key in keys:
        assert np.shape(out[key]) == np.shape(ref[key])
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-12, atol=1e-12)
