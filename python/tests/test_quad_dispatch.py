"""quadratic_diagonal picks the path of R's xtx_quad: the row kernel for a
wide sparse design with a symmetric V, the tables otherwise."""

import numpy as np
from _frames import design_matrix
import pandas as pd

import XtX
from XtX import quadratic_diagonal
from XtX import _ops, _rows


def _data(n=4000):
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        dict(
            y=rng.normal(size=n),
            x=rng.normal(size=n),
            f=pd.Categorical(rng.choice(list("abcdefghij"), n)),
            g=pd.Categorical(rng.choice([f"g{i:03d}" for i in range(40)], n)),
        )
    )


def _V(p, sym=True, seed=3):
    A = np.random.default_rng(seed).normal(size=(p, p))
    return A.T @ A if sym else A


def test_the_predicate_follows_the_width():
    d = _data()
    assert _ops.quad_sparse_rows(design_matrix("y ~ f * g + x", d))
    assert not _ops.quad_sparse_rows(design_matrix("y ~ f * x", d))  # p < 128


def test_wide_symmetric_takes_the_row_kernel_bitwise():
    D = design_matrix("y ~ f * g + x", _data())
    V = _V(D.p)
    assert np.array_equal(quadratic_diagonal(D, V), _rows.quad(D, V))
    assert not np.array_equal(_ops.quad(D, V), _rows.quad(D, V))


def test_wide_nonsymmetric_takes_the_tables_bitwise():
    D = design_matrix("y ~ f * g + x", _data())
    V = _V(D.p, sym=False)
    assert np.array_equal(quadratic_diagonal(D, V), _ops.quad(D, V))


def test_narrow_takes_the_tables_bitwise():
    D = design_matrix("y ~ f * x", _data())
    V = _V(D.p)
    assert np.array_equal(quadratic_diagonal(D, V), _ops.quad(D, V))


def test_extreme_V_takes_the_row_kernel_bitwise():
    # R's range guard: entries outside [1e-100, 1e100] skip the tables.
    D = design_matrix("y ~ f * x", _data())
    for sym in (True, False):
        for k in (1e-120, 1e120):
            V = _V(D.p, sym=sym)
            V[0, 0] = k
            assert quadratic_diagonal(D, V).tobytes() == _rows.quad(D, V).tobytes()


def test_quadratic_product_range_guard():
    from XtX import _core

    assert _core.safe_product(np.array([0., 1e-100, -1e100]))
    for value in (1e-101, 1e101, np.nan, np.inf):
        assert not _core.safe_product(np.array([1., value]))


def test_weighted_diagonal_at_and_beyond_the_entry_bounds():
    # Squaring first would lose every nonzero entry to underflow or overflow.
    X = XtX.from_array(np.diag([0., 1e-200, -1e200, 1e-201, 1e201]))
    w = np.array([1., 1e100, 1e-100, 1e100, 1e-100])
    expected = [0., 1e-300, 1e300, 1e-302, 1e302]
    np.testing.assert_allclose(XtX.gram_diagonal(X, weights=w), expected, rtol=1e-15, atol=0.)


def test_overflowing_tables_fall_back_to_the_row_kernel(monkeypatch):
    d = _data()
    d["x"] = d["x"] * 1e160  # x^2 V overflows in the tables
    D = design_matrix("y ~ f * x", d)
    V = _V(D.p)
    assert not np.all(np.isfinite(_ops.quad(D, V)))
    assert np.array_equal(quadratic_diagonal(D, V), _rows.quad(D, V), equal_nan=True)
    # and the fallback is what returns, whatever the tables gave
    D2 = design_matrix("y ~ f * x", _data())
    V2 = _V(D2.p)
    monkeypatch.setattr(_ops, "quad", lambda x, V: np.full(x.n, np.inf))
    assert quadratic_diagonal(D2, V2).tobytes() == _rows.quad(D2, V2).tobytes()


def test_quadratic_forms_leave_out_terms_without_changing_them():
    d = _data(300)
    d.loc[3, "x"] = 0.0
    D = design_matrix("y ~ f * x + g", d)
    E = D.model_spec.get_model_matrix(d.assign(x=d.x + 1)).__wrapped__
    F = D.model_spec.get_model_matrix(d.assign(f="b")).__wrapped__
    s = np.random.default_rng(1).uniform(1, 2, D.n)
    at = {nm: j for j, nm in enumerate(D.columns)}
    keeps = [[at["x"]], [at["x"], at["f[T.c]"]], [at["f[T.b]"], at["x"], 0], [5, 5, at["x"]], list(range(D.p))[::-1], [0]]
    for J in (D, s * D, E - D, F - D, s * (E - D), s * E - D, D - D):
        X = np.asarray(J)
        for keep in keeps:
            V = _V(len(keep))
            want = np.einsum("ij,jk,ik->i", X[:, keep], V, X[:, keep])
            np.testing.assert_allclose(quadratic_diagonal(J[:, keep], V), want, rtol=1e-9, atol=1e-9)
        V, b = _V(D.p), np.arange(1.0, D.p + 1)
        out = dict(fit=J @ b, var=quadratic_diagonal(J, V))
        np.testing.assert_allclose(out["fit"], X @ b, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(out["var"], np.einsum("ij,jk,ik->i", X, V, X), rtol=1e-9, atol=1e-9)


def test_quadratic_forms_of_designs_with_other_terms():
    x, z = np.random.default_rng(2).normal(size=(2, 50))
    D1 = XtX.from_blocks([dict(names=["a", "b"], values=[x, z])], n=50)
    D0 = XtX.from_blocks([dict(names=["a"], values=[z]), dict(names=["b"], values=[x])], n=50)
    J, V = D1 - D0, _V(2)
    X = np.column_stack([x - z, z - x])
    np.testing.assert_allclose(quadratic_diagonal(J[:, [1]], V[1:, 1:]), V[1, 1] * X[:, 1] ** 2)
    out = dict(fit=J @ np.ones(2), var=quadratic_diagonal(J, V))
    np.testing.assert_allclose(out["fit"], X.sum(1), atol=1e-12)
    np.testing.assert_allclose(out["var"], np.einsum("ij,jk,ik->i", X, V, X))


def test_repeated_factor_prediction_reads_current_codes_and_scales():
    from XtX import _core

    codes = np.array([2, 2, 1, 3, 2, 3, 1], dtype=np.int32)
    factor = ("f", 0, codes, (np.arange(3, dtype=np.int32), 3))
    D = _core.Design(len(codes), 4, [(0, 1, []), (1, 3, [factor])])
    b = np.arange(4.0)
    V = np.diag(b**2)
    # Input arrays are borrowed. A zero code denotes a missing value.
    for code in (2, 3, 0, 1):
        codes[0] = code
        y = np.where(codes == 0, np.nan, codes)
        xb = _core.rows(0, D, b, None, 1, 2)[:, 0]
        q = _core.rows(3, D, V, None, 1, 2)
        np.testing.assert_array_equal(xb, y)
        np.testing.assert_array_equal(q, y**2)
    scale = np.arange(len(codes), dtype=float)
    scaled = (D, scale, None, None, None)
    xb = _core.rows(0, scaled, b, None, 1, 2)[:, 0]
    q = _core.rows(3, scaled, V, None, 1, 2)
    np.testing.assert_array_equal(xb, scale * codes)
    np.testing.assert_array_equal(q, (scale * codes)**2)
