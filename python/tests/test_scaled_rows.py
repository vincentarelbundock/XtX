import numpy as np
from _frames import design_matrix
import pandas as pd

import XtX
from XtX._design import quadratic_diagonal
from XtX import _ops, _rows


def test_scaled_sparse_quad(monkeypatch):
    data = pd.DataFrame({"f": pd.Categorical(np.arange(160))})
    base = design_matrix("0 + f", data)
    # Simulate the structured table cap without allocating a huge covariance.
    base._cache["struct_ok"] = False
    scale = np.arange(base.n, dtype=float) - 50
    design = base * scale

    def no_dense(*args, **kwargs):
        raise AssertionError("a sparse quadratic form should use the row kernel")

    monkeypatch.setattr(_ops, "dense_chunks", no_dense)
    np.testing.assert_array_equal(quadratic_diagonal(design, np.eye(base.p)), scale**2)


def test_row_kernels_apply_scales():
    design = design_matrix("x * f", pd.DataFrame({"x": [1., 2., 3.], "f": list("aba")})) * [2., 0., -3.]
    X = design.to_numpy()
    np.testing.assert_array_equal(_rows.mult(design, np.ones((design.p, 1))), X.sum(1)[:, None])
    np.testing.assert_array_equal(_rows.crossprod(design, np.ones((design.n, 1))), X.sum(0)[:, None])
    np.testing.assert_array_equal(_rows.gram(design), X.T @ X)
    np.testing.assert_array_equal(_rows.quad(design, np.eye(design.p)), (X**2).sum(1))
    np.testing.assert_array_equal(_rows.finite(design * [1., np.nan, 2.]), [True, False, True])


def test_scale_planning():
    from XtX import _core

    s = np.array([0., 1e-50, -1e50])
    w = np.array([-1., 1., 2.])
    b = np.asfortranarray([[0., 1e100], [1e-100, 0.]])
    assert _core.can_fold(s, s, s, w, b)
    for i in range(5):
        args = [s, s, s, w, b]
        args[i] = np.array([1e-101])
        assert not _core.can_fold(*args)
    assert not _core.can_fold(None, None, None, None, np.array([np.nan]))
    np.testing.assert_array_equal(_core.scale_product(s, s, w), (s * s) * w)
    np.testing.assert_array_equal(_core.scale_product(s, np.array([2.])), s * 2)
    assert _core.scale_product(s[:0], w[:1]).size == 0
    with np.testing.assert_raises(ValueError):
        _core.scale_product(s, w[:2])
