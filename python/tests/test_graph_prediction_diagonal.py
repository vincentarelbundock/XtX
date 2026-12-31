"""Backward propagation through a product with a transposed design."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("extract", [np.diag, np.diagonal, lambda z: z.diagonal()])
def test_prediction_diagonal_and_live_product(structured, extract):
    rng = np.random.default_rng(12)
    if structured:
        d = design_matrix("~x*g", pd.DataFrame(dict(x=rng.normal(size=63), g=list("abc") * 21)))
    else:
        d = XtX.from_array(rng.normal(size=(63, 6)))
    v = rng.normal(size=(d.p, d.p))  # intentionally asymmetric
    m = d @ v
    full = m @ d.T
    with XtX.design_fuse() as f:
        left = d @ v
        z = left @ d.T
        a = extract(z)
        outputs = [left, a, z.trace()]
        stages, steps = f._plan(f._state(outputs))
        assert stages[z.number] == -1
        assert stages[left.number] >= 0
        assert "contraction" in dict(steps)
        got, diag, trace = f.compute(outputs)
        np.testing.assert_allclose(got, m)
        np.testing.assert_allclose(diag, full.diagonal(), atol=1e-12)
        np.testing.assert_allclose(trace, full.trace(), atol=1e-12)
        assert not diag.flags.writeable
        np.testing.assert_allclose(f.compute(z), full)


def test_prediction_uses_computed_operand_and_full_output():
    rng = np.random.default_rng(43)
    d = XtX.from_array(rng.normal(size=(20, 3)))
    with XtX.design_fuse() as f:
        left = d @ np.eye(d.p)
        m = f.compute(left)
        m[1] = 0
        z = left @ d.T
        a = np.diag(z)
        assert f.compute(a)[1] == 0
    with XtX.design_fuse() as f:
        z = d @ np.eye(d.p) @ d.T
        output = [z, np.diag(z), np.diagonal(z, 1)]
        assert "contraction" not in dict(f._plan(f._state(output))[1])
        full, diag, offset = f.compute(output)
        np.testing.assert_array_equal(diag, full.diagonal())
        np.testing.assert_array_equal(offset, full.diagonal(1))


@pytest.mark.parametrize("rows", [2, 8])
def test_rectangular_diagonal(rows):
    d = XtX.from_array(np.arange(15.).reshape(5, 3))
    m = np.arange(rows*6.).reshape(rows, 6)[:, ::2]
    with XtX.design_fuse() as f:
        z = f.input(m) @ d.T
        a = np.diag(z)
        assert f._plan(f._state(a))[0][z.number] == -1
        np.testing.assert_array_equal(f.compute(a), np.diag(m @ d.T))


def test_diagonal_after_inverse_action():
    rng = np.random.default_rng(88)
    d = XtX.from_array(rng.normal(size=(201, 5)))
    expected = np.diag(d @ np.linalg.inv(d.T @ d) @ d.T)
    with XtX.design_fuse() as f:
        v = np.linalg.inv(d.T @ d)
        z = d @ v @ d.T
        a = np.diag(z)
        assert f._plan(f._state(a))[0][z.number] == -1
        np.testing.assert_allclose(f.compute(a), expected)


def test_diagonal_declines_unusual_operands():
    d = XtX.from_array(np.arange(15.).reshape(5, 3))
    with XtX.design_fuse() as f:
        v = np.arange(3.)
        np.testing.assert_array_equal(f.compute(np.diag(f.input(v) @ d.T)), np.diag(v @ d.T))
    with XtX.design_fuse() as f, pytest.raises(ValueError, match="operand has shape"):
        f.compute(np.diag(f.input(np.ones((5, 2))) @ d.T))
    with XtX.design_fuse() as f, np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        # Only an off-diagonal element multiplies infinity by zero.
        m = np.ones((5, 3))
        m[1, 0] = np.inf
        f.compute(np.diag(f.input(m) @ d.T))


def test_diagonal_propagates_through_gram_transpose():
    x = np.random.default_rng(61).normal(size=(43, 7))
    d = XtX.from_array(x)
    with XtX.design_fuse() as f:
        g = d.T @ d
        t = g.T
        a = np.diag(t)
        stages, steps = f._plan(f._state(a))
        assert stages[g.number] == stages[t.number] == -1
        assert [s for s, _ in steps] == ["diagonal", "collect"]
        np.testing.assert_allclose(f.compute(a), np.diag((x.T @ x).T))
        np.testing.assert_allclose(f.compute(t), (x.T @ x).T)
