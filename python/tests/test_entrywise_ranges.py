"""Power the actual entries if component powers would overflow or underflow."""
import numpy as np
import pandas as pd

from _frames import design_matrix


def test_integer_transform_has_double_values():
    d = pd.DataFrame({"x": np.array([20, -20], dtype=np.int8)})
    D = design_matrix("~ x", d)
    for A in (D * D, D ** 2):
        np.testing.assert_array_equal(np.asarray(A), np.asarray(D) ** 2)
        np.testing.assert_array_equal(np.asarray(A.to_formulaic()), np.asarray(D) ** 2)
        assert A.model_spec is None


def test_representable_interactions_and_scales():
    d = pd.DataFrame({"x": [1e200, 1e-200], "z": [2e-200, -3e200]})
    D = design_matrix("~ x:z", d)
    S = design_matrix("~ 0 + x", d) * d.z.to_numpy()[:, None]
    for A in (D, D[:, [1, 0, 1]], S):
        M = np.asarray(A)
        with np.errstate(over="raise", invalid="raise", under="raise"):
            np.testing.assert_array_equal(np.asarray(A ** 2), M ** 2)
            np.testing.assert_array_equal(np.asarray(A * A), M * M)
            np.testing.assert_array_equal(np.asarray(A ** 3), M ** 3)


def test_high_power_of_ordinary_components():
    D = design_matrix("~ 0 + x:z", pd.DataFrame({"x": [2.], "z": [.5]}))
    np.testing.assert_array_equal(np.asarray(D ** 2048), [[1.]])


def test_indicator_products_keep_structure():
    d = pd.DataFrame({"x": np.arange(12), "f": list("abc") * 4, "g": list("uv") * 6})
    for formula in ("~ f * g + x * f", "~ 0 + f + x"):
        D = design_matrix(formula, d)
        M = np.arange(D.size).reshape(D.shape) - 11
        for A in (D, D * (d.x.to_numpy() - 4)[:, None]):
            ref = np.asarray(A) * M
            for B in (A * M, M * A):
                assert B._structure is not None
                np.testing.assert_array_equal(np.asarray(B), ref)
                np.testing.assert_array_equal(B.sum(axis=1), ref.sum(axis=1))
                np.testing.assert_array_equal(B.sum(axis=0), ref.sum(axis=0))
                np.testing.assert_array_equal(B.T @ B, ref.T @ ref)


def test_indicator_products_preserve_nonfinite_zeros():
    D = design_matrix("~ 0 + f", pd.DataFrame({"f": list("abc")}))
    M = np.ones(D.shape)
    M[0, 1] = np.inf
    with np.errstate(invalid="ignore"):
        np.testing.assert_array_equal(D * M, np.asarray(D) * M)
