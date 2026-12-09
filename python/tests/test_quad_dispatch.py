"""quadratic_diagonal picks the path of R's xtx_quad: the row kernel for a
wide sparse design with a symmetric V, the tables otherwise."""

import numpy as np
import pandas as pd

import XtX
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
    assert _ops.quad_sparse_rows(XtX.design_matrix("y ~ f * g + x", d))
    assert not _ops.quad_sparse_rows(XtX.design_matrix("y ~ f * x", d))  # p < 128


def test_wide_symmetric_takes_the_row_kernel_bitwise():
    D = XtX.design_matrix("y ~ f * g + x", _data())
    V = _V(D.p)
    assert np.array_equal(XtX.quadratic_diagonal(D, V), _rows.quad(D, V))
    assert not np.array_equal(_ops.quad(D, V), _rows.quad(D, V))


def test_wide_nonsymmetric_takes_the_tables_bitwise():
    D = XtX.design_matrix("y ~ f * g + x", _data())
    V = _V(D.p, sym=False)
    assert np.array_equal(XtX.quadratic_diagonal(D, V), _ops.quad(D, V))


def test_narrow_takes_the_tables_bitwise():
    D = XtX.design_matrix("y ~ f * x", _data())
    V = _V(D.p)
    assert np.array_equal(XtX.quadratic_diagonal(D, V), _ops.quad(D, V))
