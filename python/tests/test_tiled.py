"""Private host interface for compiled row expressions."""

import numpy as np
import pytest
from scipy.special import expit

import XtX
from XtX._tiled import tiled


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
        assert tiled(d, None, [one], [x], g=0) is None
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
