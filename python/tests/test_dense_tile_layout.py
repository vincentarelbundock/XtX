"""Dense tile inputs can be read directly in either contiguous order."""

import numpy as np
import pytest

from XtX import _core
from XtX._plan import KIND


@pytest.mark.parametrize("x_order", ["C", "F"])
@pytest.mark.parametrize("workers", [1, 4])
def test_dense_tiles_borrow_readonly_inputs(x_order, workers):
    rng = np.random.default_rng(1765)
    n, p = 40997, 7
    x = np.array(rng.normal(size=(n, p)), order=x_order)
    b, y = rng.normal(size=p), rng.normal(size=n)
    x.setflags(write=False)
    ops = np.array([(1, -1, -1), (2, 0, -1)], dtype=np.intc)
    outputs = ["product", "cross", "colsum", "gram_diagonal", "gram_diagonal"]
    panel = np.array([[KIND[k] for k in outputs], [0, 1, -1, -1, 1]], dtype=np.intc)
    actual = _core.tile_expr(x, b, ops, (y,), -1, -1, -1, workers, panel)
    expected = [x @ b, x.T @ y, x.sum(axis=0), (x*x).sum(axis=0), (x*x).T @ y]
    for v, ref in zip(actual, expected, strict=True):
        np.testing.assert_allclose(v, ref, atol=1e-9)

    # The Hessian needs writable scratch even when the panel above did not.
    gram, _, _ = _core.tile_expr(x, b, ops, (np.abs(y),), -1, 1, -1, workers)
    np.testing.assert_allclose(gram, x.T @ (np.abs(y)[:, None]*x), atol=1e-9)
    for v_order in ("C", "F"):
        v = np.array(rng.normal(size=(p, p)), order=v_order)
        v.setflags(write=False)
        eta, q = _core.dense_quad(x, v, workers, b)
        np.testing.assert_allclose(eta, x @ b, atol=1e-11)
        np.testing.assert_allclose(q, np.sum((x @ v)*x, axis=1), atol=1e-11)
