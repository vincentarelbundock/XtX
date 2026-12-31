"""Products against a column of ones have an exact integer reference."""

import numpy as np
import pytest

import XtX


def products(X, Z, u):
    return dict(g=X.T @ u, xz=X.T @ (u[:, None] * Z), zx=Z.T @ (u[:, None] * X))


@pytest.mark.parametrize("n", [6, 131072])
@pytest.mark.parametrize("threads", [1, 4])
def test_mixed_accumulation(n, threads):
    pd = pytest.importorskip("pandas")
    model_matrix = pytest.importorskip("formulaic").model_matrix
    previous = XtX.options(threads=threads)
    try:
        by = np.repeat([1, 2], n // 2)
        X = model_matrix("~ 0 + f", pd.DataFrame(dict(f=pd.Categorical(by))),
                         materializer=XtX.FormulaicMaterializer)
        plan = XtX.design_compile(products, designs=("X", "Z"), rows="u", coefficients=None)
        data = dict(X=X, Z=np.ones((n, 1)))
        step, grouped = plan.bind(data), plan.bind(data, by=by)
        def weighted(X, u):
            return dict(g=X.T @ u, H=X.T @ (u[:, None] * X))

        pair = XtX.design_prepare(weighted, X, coefficients=None, rows="u")
        for large in (1e16, 1e20):
            u = np.zeros(n)
            u[[0, 1, n // 2 - 1, n - 1]] = [large, 1, -large, -3]
            np.testing.assert_array_equal(X.T @ u, [1, -3])
            if n == 6:
                scales = np.r_[np.ones(128), -1.]
                np.testing.assert_array_equal(X.T @ np.outer(u, scales), np.outer([1, -3], scales))
            np.testing.assert_array_equal(X.T @ (u[:, None] * X), np.diag([1, -3]))
            result = pair(u=u)
            np.testing.assert_array_equal(result["g"], [1, -3])
            np.testing.assert_array_equal(result["H"], np.diag([1, -3]))
            for names in (["g"], ["xz"], ["zx"], ["g", "xz", "zx"], ["zx", "g", "xz"]):
                got = step(u=u, outputs=names)
                assert list(got) == names
                for key in names:
                    np.testing.assert_array_equal(got[key].ravel(), [1, -3])
            direct = XtX.design_statistic(X, "sum", by=by, weights=u)
            np.testing.assert_array_equal(direct.values, np.diag([1, -3]))
            result = grouped(u=u)
            for key in ("g", "xz", "zx"):
                np.testing.assert_array_equal(result[key].ravel(), [1, 0, 0, -3])
    finally:
        XtX.options(**previous)
