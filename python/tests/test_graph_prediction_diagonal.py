"""Backward propagation through a product with a transposed design."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _graph_checks import assert_float_behavior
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
        first, second = f.compute([a, np.diag(z.T)])
        assert first[1] == second[1] == 0
    with XtX.design_fuse() as f:
        z = d @ np.eye(d.p) @ d.T
        output = [z, np.diag(z), np.diagonal(z, 1)]
        assert "contraction" not in dict(f._plan(f._state(output))[1])
        full, diag, offset = f.compute(output)
        np.testing.assert_array_equal(diag, full.diagonal())
        np.testing.assert_array_equal(offset, full.diagonal(1))


@pytest.mark.parametrize("live", [False, True])
def test_transpose_diagonals_share_one_projection(live):
    rng = np.random.default_rng(123)
    d = XtX.from_array(rng.normal(size=(53, 5)))
    v = rng.normal(size=(5, 5))
    with XtX.design_fuse() as f:
        m = d @ v
        z = m @ d.T
        outputs = [z.T.diagonal(), np.diag(z)]
        if live:
            outputs.append(m.sum())
        stages, steps = f._plan(f._state(outputs))
        assert (stages[m.number] >= 0) == live
        assert [k for k, _ in steps if k in ("stream", "contraction", "copy")] == [
            "contraction" if live else "stream", "copy"]
        a, b, *extra = f.compute(outputs)
    assert not a.flags.writeable and not b.flags.writeable
    assert not np.shares_memory(a, b)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, np.diag(d @ v @ d.T), atol=1e-12)
    if live:
        np.testing.assert_allclose(extra[0], (d @ v).sum())


@pytest.mark.parametrize("rows", [2, 8])
def test_rectangular_diagonal(rows):
    d = XtX.from_array(np.arange(15.).reshape(5, 3))
    m = np.arange(rows*6.).reshape(rows, 6)[:, ::2]
    with XtX.design_fuse() as f:
        z = f.input(m) @ d.T
        a = np.diag(z)
        assert f._plan(f._state(a))[0][z.number] == -1
        np.testing.assert_array_equal(f.compute(a), np.diag(m @ d.T))


@pytest.mark.parametrize("solve", [False, True])
def test_diagonal_after_inverse_action(solve):
    rng = np.random.default_rng(88)
    d = XtX.from_array(rng.normal(size=(201, 5)))
    expected = np.diag(d @ np.linalg.inv(d.T @ d) @ d.T)
    with XtX.design_fuse() as f:
        g = d.T @ d
        v = np.linalg.solve(g, np.eye(d.p)) if solve else np.linalg.inv(g)
        z = d @ v @ d.T
        a = np.diag(z)
        stages, steps = f._plan(f._state(a))
        assert stages[z.number] == -1
        assert dict(steps)["stream"][-1] == v.number
        np.testing.assert_allclose(f.compute(a), expected)


def test_diagonal_declines_unusual_operands():
    d = XtX.from_array(np.arange(15.).reshape(5, 3))
    with XtX.design_fuse() as f:
        v = np.arange(3.)
        np.testing.assert_array_equal(f.compute(np.diag(f.input(v) @ d.T)), np.diag(v @ d.T))
    with XtX.design_fuse() as f, pytest.raises(ValueError, match="operand has shape"):
        f.compute(np.diag(f.input(np.ones((5, 2))) @ d.T))

    # Only an off-diagonal element multiplies infinity by zero.
    m = np.ones((5, 3))
    m[1, 0] = np.inf

    def fused():
        with XtX.design_fuse() as f:
            return f.compute(np.diag(f.input(m) @ d.T))

    with np.errstate(invalid="raise"):
        assert_float_behavior(lambda: np.diag(m @ d.T), fused)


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


@pytest.mark.parametrize("structured", [False, True])
def test_private_product_streams_and_can_be_requested_later(structured):
    rng = np.random.default_rng(372)
    n = 17003
    if structured:
        frame = pd.DataFrame(dict(x=rng.normal(size=n), g=pd.Categorical(np.arange(n) % 4)))
        d = design_matrix("~x*g", frame)
    else:
        d = XtX.from_array(rng.normal(size=(n, 8)))
    # Asymmetric and noncontiguous. Force multiple blocks with a short tail.
    v = rng.normal(size=(d.p, d.p*2))[:, ::2]
    left = d @ v
    expected = np.einsum("ij,ij->i", left, np.asarray(d))
    with XtX.design_fuse() as f:
        m = d @ v
        z = m @ d.T
        a = np.diag(z.T)
        stages, steps = f._plan(f._state(a))
        assert stages[m.number] == stages[z.number] == -1
        assert [name for name, _ in steps] == ["stream", "collect"]
        result = f.compute(a)
        assert not result.flags.writeable
        np.testing.assert_allclose(result, expected, atol=1e-12)
        np.testing.assert_allclose(f.compute(m), left, atol=1e-12)


def test_shared_left_stays_live_for_a_second_consumer():
    rng = np.random.default_rng(173)
    d = XtX.from_array(rng.normal(size=(37, 3)))
    v = rng.integers(-5, 5, size=(d.p, d.p))
    with XtX.design_fuse() as f:
        m = d @ v
        outputs = [np.diag(m @ d.T), m.sum()]
        stages, steps = f._plan(f._state(outputs))
        assert stages[m.number] >= 0
        assert "stream" not in dict(steps)
        diag, total = f.compute(outputs)
    np.testing.assert_allclose(diag, np.diag((d @ v) @ d.T))
    np.testing.assert_allclose(total, (d @ v).sum())


def test_refused_stream_retries_contraction_before_square(monkeypatch):
    from XtX import _plan

    # The operand exceeds the product bound, but the resulting left matrix is safe.
    d = XtX.from_array(np.zeros((43, 5)))
    v = np.full((5, 5), 1e130)
    seen = []
    contract = _plan.contraction

    def checked(ids, get):
        seen.append(ids)
        return contract(ids, get)

    monkeypatch.setattr(_plan, "contraction", checked)
    with XtX.design_fuse() as f:
        z = (d @ v) @ d.T
        outputs = [np.diag(z), np.diag(z.T)]
        assert "stream" in dict(f._plan(f._state(outputs))[1])
        for a in f.compute(outputs):
            np.testing.assert_array_equal(a, np.zeros(d.n))
    assert len(seen) == 1


def test_prediction_preserves_cancelling_dot_with_or_without_left():
    # A vectorized reduction such as vecdot may group the middle terms
    # before the first and last entries, changing zero to twelve.
    d = XtX.from_array(np.ones((61, 16)))
    v = np.zeros((16, 16))
    v[0] = 1.
    v[0, [0, -1]] = 1e16, -1e16
    for live in (False, True):
        with XtX.design_fuse() as f:
            m = d @ v
            a = np.diag(m @ d.T)
            result = f.compute([a, m] if live else [a])[0]
        np.testing.assert_array_equal(result, np.zeros(d.n))


@pytest.mark.parametrize("solve", [False, True])
@pytest.mark.parametrize("extract", [np.trace, lambda z: z.trace(), lambda z: z.diagonal()])
def test_matrix_methods_stream_after_deferred_solve(solve, extract):
    d = XtX.from_array(np.random.default_rng(997).normal(size=(61, 4)))
    v = np.linalg.inv(d.T @ d)
    expected = extract(d @ v @ d.T)
    with XtX.design_fuse() as f:
        g = d.T @ d
        coeff = np.linalg.solve(g, np.eye(d.p)) if solve else np.linalg.inv(g)
        a = extract(d @ coeff @ d.T)
        assert "stream" in dict(f._plan(f._state(a))[1])
        np.testing.assert_allclose(f.compute(a), expected, atol=1e-13)


def test_structured_stream_validates_coefficients():
    from XtX import _core

    d = design_matrix("~ x", pd.DataFrame(dict(x=np.arange(6.)))).__wrapped__
    core = d._core_design()
    for v in (np.array(1.), np.ones(d.p), np.ones((d.p, d.p+1))):
        with pytest.raises(ValueError):
            _core.contract_mult(core, v, 1, True)
    assert _core.contract_mult(core, np.full((d.p, d.p), np.inf), 1, True) is None
