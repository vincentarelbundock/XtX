import numpy as np
import pandas as pd

import XtX
from XtX import _ops, _rows


def test_scaled_sparse_quad(monkeypatch):
    data = pd.DataFrame({"f": pd.Categorical(np.arange(160))})
    base = XtX.design_matrix("0 + f", data)
    # Simulate the structured table cap without allocating a huge covariance.
    base._cache["struct_ok"] = False
    scale = np.arange(base.n, dtype=float) - 50
    design = base * scale

    def no_dense(*args, **kwargs):
        raise AssertionError("a sparse quadratic form should use the row kernel")

    monkeypatch.setattr(_ops, "dense_chunks", no_dense)
    np.testing.assert_array_equal(XtX.quadratic_diagonal(design, np.eye(base.p)), scale**2)


def test_row_kernels_apply_scales():
    design = XtX.design_matrix("x * f", pd.DataFrame({"x": [1., 2., 3.], "f": list("aba")})) * [2., 0., -3.]
    X = design.to_numpy()
    np.testing.assert_array_equal(_rows.mult(design, np.ones((design.p, 1))), X.sum(1)[:, None])
    np.testing.assert_array_equal(_rows.crossprod(design, np.ones((design.n, 1))), X.sum(0)[:, None])
    np.testing.assert_array_equal(_rows.gram(design), X.T @ X)
    np.testing.assert_array_equal(_rows.quad(design, np.eye(design.p)), (X**2).sum(1))
    np.testing.assert_array_equal(_rows.finite(design * [1., np.nan, 2.]), [True, False, True])
