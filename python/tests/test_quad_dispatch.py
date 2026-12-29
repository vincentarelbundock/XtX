"""quadratic_diagonal picks the path of R's xtx_quad: the row kernel for a
wide sparse design with a symmetric V, the tables otherwise."""

import numpy as np
from _frames import design_matrix
import pandas as pd

import XtX
from XtX._design import quadratic_diagonal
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


def test_in_range_matches_the_core_scan():
    from XtX import _core

    assert _core.in_range(np.array([0., 1e-200, -1e200]))
    assert not _core.in_range(np.array([1e-201, 1e201]))
    assert _core.in_range(np.array([0.0, 1e-100, -1e100]), 1e-100, 1e100)
    assert not _core.in_range(np.array([1e-101]), 1e-100, 1e100)
    assert not _core.in_range(np.array([1e101]), 1e-100, 1e100)
    assert not _core.in_range(np.array([1.0, np.nan]), 1e-100, 1e100)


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
