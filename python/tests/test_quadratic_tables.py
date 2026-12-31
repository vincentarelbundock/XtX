"""The pair table indexes every shared categorical variable only once."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from XtX import _core
from XtX._design import quadratic_diagonal


@pytest.mark.parametrize("formula", ["~ x*f", "~ x*f*g", "~ f:g + g:h", "~ f:g + h:f + g:h"])
def test_quadratic_shared_factors(formula):
    rng = np.random.default_rng(55291)
    n = 4103
    df = pd.DataFrame({f: pd.Categorical(rng.integers(l, size=n)) for f, l in zip("fgh", [7, 3, 5])})
    df["x"] = rng.normal(size=n)
    d = design_matrix(formula, df)
    X = np.asarray(d)
    V = np.asfortranarray(rng.normal(size=(d.p, d.p)))  # asymmetric
    b = rng.normal(size=d.p)
    expected = np.sum((X @ V) * X, axis=1)
    np.testing.assert_allclose(quadratic_diagonal(d, V), expected, atol=1e-12)
    for threads in (1, 4):
        xb, q = _core.contract_predict(d._core_design(), b, V, _core.TABLE_CAP, threads)
        np.testing.assert_allclose(xb, X @ b, atol=1e-12)
        np.testing.assert_allclose(q, expected, atol=1e-12)


def test_quadratic_different_codes_do_not_share_levels():
    # Even the same variable id must not discard pairs if the code vectors differ.
    a = np.array([1, 1, 2, 2], dtype=np.int32)
    b = np.array([1, 2, 1, 2], dtype=np.int32)
    cmap = (np.arange(2, dtype=np.int32), 2)
    d = _core.Design(4, 4, [(0, 2, [("f", 0, a, cmap)]), (2, 2, [("f", 0, b, cmap)])])
    V = np.arange(16.0).reshape(4, 4)
    X = np.column_stack([np.eye(2)[a-1], np.eye(2)[b-1]])
    _, q = _core.contract_predict(d, None, V, _core.TABLE_CAP, 1)
    np.testing.assert_array_equal(q, np.sum((X @ V) * X, axis=1))


@pytest.mark.parametrize("formula", ["~ f + x", "~ f + g + x", "~ f * g + x", "~ f * x"])
def test_ordered_tables(formula):
    from XtX import design_fuse

    df = pd.DataFrame(dict(x=np.ones(300), f=list("abcdefghij") * 30, g=np.repeat(list("abc"), 100)))
    d = design_matrix(formula, df).__wrapped__
    x = np.asarray(d)
    b = np.arange(d.p, dtype=float)
    v = np.eye(d.p)
    v[:2, :2] = [[1e16, -1e16], [-1e16, 1e16 + 2]]  # SPD, folding loses a unit
    expected = np.diag(x @ v @ x.T)
    # BLAS can reorder the final dot on non-cancelling rows of size 1e16.
    active = x[:, 1] == 1
    assert active.any()
    core = d._core_design()
    assert _core.contract_predict(core, b, v, 1., 1, True) is None
    fit, q = _core.contract_predict(core, b, v, _core.TABLE_CAP, 4, True)
    np.testing.assert_array_equal(q[active], expected[active])
    np.testing.assert_allclose(q, expected, rtol=1e-15)
    np.testing.assert_array_equal(fit, x @ b)
    with design_fuse() as f:
        f.output(fit=d @ b, q=np.diag(d @ v @ d.T))
    np.testing.assert_array_equal(f["q"], q)
