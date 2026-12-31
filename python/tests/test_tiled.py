"""Private host interface for compiled row expressions."""

import numpy as np
import pytest
from scipy.special import expit

import XtX
from XtX._tiled import tiled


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
    ops = [(1, -1, -1), (15, 0, -1), (2, 0, -1), (2, 1, -1), (4, 2, 1),
           (4, 3, 1), (5, 1, 5), (5, 4, 4)]
    gram, rhs, total = tiled(d, beta, ops, [y, 1.], g=4, h=6, total=7)
    p = expit(x @ beta)
    np.testing.assert_allclose(gram, x.T @ ((p * (1 - p))[:, None] * x), atol=1e-9)
    np.testing.assert_allclose(rhs, x.T @ (y - p), atol=1e-9)
    np.testing.assert_allclose(total, np.sum((y - p) ** 2))

    # No predictor, signed multipliers and optional outputs.
    ops = [(2, 0, -1)]
    gram, rhs, total = tiled(d, None, ops, [y], h=0)
    assert rhs is None and total == 0
    np.testing.assert_allclose(gram, x.T @ (y[:, None] * x), atol=1e-9)
    gram, rhs, total = tiled(d, None, ops, [y], g=0)
    assert gram is None and total == 0
    np.testing.assert_allclose(rhs, x.T @ y, atol=1e-9)
    gram, rhs, total = tiled(d, None, ops, [y], total=0)
    assert gram is None and rhs is None
    np.testing.assert_allclose(total, y.sum())


def test_reject_invalid_programs_and_fallback():
    d = XtX.from_array(np.eye(3))
    one = (2, 0, -1)
    for ops in [[], [one] * 129, [(2, 1, -1)], [(3, 0, 0)], [(1, -1, -1)], [(100, -1, -1)]]:
        assert tiled(d, None, ops, [1.], h=0) is None
    assert tiled(d, None, [one], [1.], h=1) is None
    assert tiled(d, None, [one], [np.ones(2)], g=0) is None
    assert tiled(d, None, [one], [np.ones(6)[::2]], g=0) is None
    assert tiled(d * 2, None, [one], [1.], h=0) is None
    for x in (np.nan, np.inf, 1e-300, 1e300):
        result = tiled(d, None, [one], [x], g=0)
        if x == 1e-300:  # tiny multipliers can retry, tiny designs cannot
            np.testing.assert_array_equal(result[1], np.full(3, x))
        else:
            assert result is None
        assert tiled(XtX.from_array(np.full((2, 2), x)), None, [one], [1.], g=0) is None
    # A later power of zero must not hide the invalid square root.
    assert tiled(d, None, [one, (13, 0, -1), (2, 1, -1), (7, 1, 2)], [-1., 0.], total=3) is None


def test_nonfinite_intermediates_cannot_be_masked():
    d = XtX.from_array(np.ones((7, 1)))
    # Overflow in a shared expression must trigger fallback even when the
    # requested result would be a finite comparison, reciprocal or sign.
    chain = [(2, 0, -1), (5, 0, 0), (14, 1, -1), (2, 1, -1)]
    for op in [(17, 2, 3), (6, 3, 2), (16, 2, -1), (15, 2, -1)]:
        assert tiled(d, None, chain + [op], [1e200, 1.], total=4) is None
    # Also guard the branch that propagates the invalid value to a product.
    assert tiled(d, None, chain + [(17, 2, 3), (3, 2, 3)], [1e200, 1.], g=5, total=4) is None


def test_graph_and_prepared_keep_projection_order_across_roots():
    pytest.importorskip("formulaic")
    from _frames import design_matrix
    from XtX._prepared import prepare

    def moments(X, b):
        w = np.exp(X @ b)
        return dict(score=X.T @ w, total=np.sum(w), gram=X.T @ (w[:, None] * X))

    pd = pytest.importorskip("pandas")
    data = pd.DataFrame(np.ones((30, 4)), columns=["x1", "x2", "x3", "x4"])
    D = design_matrix("~ x1 + x2 + x3 + x4", data)
    b = np.array([1., 1e16, -1e16, 0., 0.])
    expected = prepare(moments, D)(b=b)
    for full in (False, True):
        with XtX.design_fuse() as out:
            w = np.exp(D @ b)
            out.output(score=D.T @ w, total=w.sum())
            if full:
                out.output(gram=D.crossprod(weights=w))
            assert "tiled row expressions" in out.explain(out.outputs, analyze=True)["optimizations"]
        for key, result in out.items():
            np.testing.assert_allclose(result, expected[key], rtol=1e-14, atol=0)


def test_graph_retries_subnormal_products_without_host_fallback():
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
    ops = [(2, 0, -1), (2, 1, -1)]
    for g, h in ((0, 1), (0, -1), (-1, 1)):
        gram, score, total = tiled(d, None, ops, [u, w], g=g, h=h, total=1)
        if g >= 0:
            np.testing.assert_array_equal(score, [2.**-280])
        if h >= 0:
            np.testing.assert_array_equal(gram, [[2.**40]])
        assert total == w.sum()


@pytest.mark.parametrize("threads", [1, 4])
def test_product_ranges_across_workers(threads):
    XtX.options(threads=threads)
    x = np.zeros((100001, 5))
    x[::25000] = np.eye(5)
    w = np.zeros(len(x))
    w[::25000] = [2.**-1074, 2.**-332, 2.**-500, 2.**332, -2.**-770]
    gram, score, _ = tiled(XtX.from_array(x), None, [(2, 0, -1)], [w], g=0, h=0)
    np.testing.assert_array_equal(score, w[::25000])
    np.testing.assert_array_equal(gram, np.diag(w[::25000]))
