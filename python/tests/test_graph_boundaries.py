"""Binding, evaluation and mutation boundaries of an ordinary graph."""
import warnings

import numpy as np
import pytest

import XtX
from XtX import _core


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("decline", [False, True])
def test_reassignment_preserves_previous_dependencies(keep, decline, monkeypatch):
    a = np.arange(40.).reshape(10, 4)
    b = a + 7
    y = np.arange(10.)
    calls = []
    native = _core.tile_expr

    def tile(*args):
        calls.append("tile")
        return None if decline else native(*args)

    monkeypatch.setattr(_core, "tile_expr", tile)
    with XtX.design_fuse() as out:
        x = out.input(a)
        g = x.T @ x
        alias = g
        first = np.diag(g)
        rhs = x.T @ y
        x = out.input(b)
        g = x.T @ x
        for j in (1, 2):
            g = g + j
        out.output(first=first, rhs=rhs, last=g)
        if keep:
            out.output(alias=alias)
        stages, _ = out._plan(out._state(out.outputs))
        assert (stages[alias.number] >= 0) == keep
    if keep:
        np.testing.assert_array_equal(out["alias"], a.T @ a)
    else:
        assert calls
    np.testing.assert_array_equal(out["first"], np.diag(a.T @ a))
    np.testing.assert_array_equal(out["rhs"], a.T @ y)
    np.testing.assert_array_equal(out["last"], b.T @ b + 3)


def test_nested_edges_and_mutable_selectors():
    a = np.arange(6.)
    idx = [0, 1]
    with XtX.design_fuse() as out:
        x = out.input(a)
        parts = [x+1, x+2]
        stacked = np.stack(parts)
        parts[0] = x+3
        selected = x[idx]
        idx[:] = [4, 2]
        out.output(stacked=stacked, selected=selected)
    np.testing.assert_array_equal(out["stacked"], np.stack([a+1, a+2]))
    np.testing.assert_array_equal(out["selected"], a[idx])


def test_branch_loop_and_unused_work():
    events = []

    def helper(x, step):
        events.append(step)
        return x + step

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with XtX.design_fuse() as out:
            x = out.input(np.arange(6.))
            dead = np.log(-x)
            skipped = np.linalg.inv(out.input(np.zeros((2, 2))))
            if x.sum() > 1:
                for j in (1, 3, 5):
                    x = helper(x, j)
            else:
                raise AssertionError
            assert events == [1, 3, 5]
            assert int(x[0]) == 9
            out.output(final=x)
            stages, _ = out._plan(out._state(out.outputs))
            assert stages[dead.number] == stages[skipped.number] == -1
    assert events == [1, 3, 5]
    np.testing.assert_array_equal(out["final"], np.arange(6.) + 9)


def test_warn_error_and_callback_only_once_across_retry(monkeypatch):
    x = np.arange(60.).reshape(15,4)
    called = []

    def effect(x):
        called.append("callback")
        return x + 1

    original = _core.plan

    def plan(*args):
        called.append("plan")
        return original(*args)

    monkeypatch.setattr(_core, "plan", plan)
    monkeypatch.setattr(_core, "tile_expr", lambda *args: None)
    with pytest.warns(RuntimeWarning, match="divide by zero") as ws:
        with XtX.design_fuse() as out:
            data = out.input(np.array([0.]))
            observed = np.frompyfunc(effect, 1, 1)(data)
            warning = np.log(data)
            a = out.input(x)
            out.output(callback=observed, warning=warning, diag=np.diag(a.T@a), rhs=a.T@np.arange(15.))
            assert not called
    assert called.count("plan") >= 2
    assert called.count("callback") == len(ws) == 1
    np.testing.assert_array_equal(out["callback"], [1.])
    assert np.isneginf(out["warning"][0])
    with XtX.design_fuse() as out:
        bad = np.linalg.inv(out.input(np.zeros((2, 2))))
        with pytest.raises(np.linalg.LinAlgError):
            out.compute(bad)


def test_compute_exposes_cached_values_and_fresh_expressions():
    a = np.arange(6.)
    with XtX.design_fuse() as out:
        x = out.input(a)
        first = x+1
        assert first is x+1
        result = out.compute(first)
        result[0] = -11.
        a[::2] += 4.
        new = x+1
        out.output(first=first, twice=2*first, new=new, again=first)
    np.testing.assert_array_equal(out["new"], a+1)
    np.testing.assert_array_equal(out["first"], result)
    np.testing.assert_array_equal(out["twice"], result*2)
    assert not np.shares_memory(out["first"], out["again"])


def test_alias_and_weight_mutation_before_execution():
    x = np.arange(24.).reshape(8, 3)
    d = XtX.from_array(x.copy())
    weight = np.ones(8)
    with XtX.design_fuse() as out:
        g = d.crossprod(weights=weight)
        alias = weight[::2]
        alias *= 3
        frozen = out.compute(g)
        weight[:] = 7
        out.output(cached=g, current=d.crossprod(weights=weight))
    np.testing.assert_array_equal(out["cached"], frozen)
    np.testing.assert_allclose(frozen, x.T @ (np.tile([3,1],4)[:,None]*x))
    np.testing.assert_allclose(out["current"], x.T @ (weight[:,None]*x))


@pytest.mark.parametrize("mutate", [
    lambda z: np.put(z, [0], 0),
    lambda z: np.copyto(z, np.ones(3)),
    lambda z: np.nan_to_num(z, copy=False),
    lambda z: np.add.at(z, [1], 3),
    lambda z: np.sum(z, None, None, np.empty(())),
    lambda z: np.add(z, z, out=z),
])
def test_refuse_implicitly_deferred_writes(mutate):
    with XtX.design_fuse() as out, pytest.raises(TypeError, match="compute"):
        mutate(out.input(np.arange(3.)))


def test_cached_transpose_cannot_be_bypassed():
    x = np.arange(4.).reshape(2, 2)
    with XtX.design_fuse() as out:
        a = out.input(x)
        t = a.T
        z = np.diag(t@a)
        view = out.compute(t)
        view.resize((2,1,2), refcheck=False)
        assert t.shape == view.shape
        with pytest.raises(ValueError):
            out.compute(z)


@pytest.mark.parametrize("trace", [np.trace, lambda g: g.trace()])
def test_plain_trace_uses_diagonal_and_preserves_rank_changes(trace):
    x = np.arange(8.).reshape(4,2)
    with XtX.design_fuse() as out:
        a = out.input(x)
        g = a.T @ a
        t = trace(g)
        stages, steps = out._plan(out._state(t))
        assert stages[g.number] == -1 and steps[0][0] == "diagonal"
        assert out.compute(t) == np.trace(x.T@x)
    with XtX.design_fuse() as out:
        a = out.input(x)
        z = trace(a.T @ a)
        x.resize((2,2,2), refcheck=False)
        np.testing.assert_array_equal(out.compute(z), np.trace(x.T@x))


def test_compute_only_retains_requested_nodes():
    a = np.arange(3.)
    with XtX.design_fuse() as out:
        x = out.input(a)
        shared = x * 2
        np.testing.assert_array_equal(out.compute(shared + 1), [1., 3., 5.])
        a[:] = 5.
        # A dropped dependency reads the current array when evaluated again.
        np.testing.assert_array_equal(out.compute(shared + 2), [12., 12., 12.])
        out.compute(shared)
        a[:] = 10.
        out.output(z=shared + 3)
    np.testing.assert_array_equal(out["z"], [13., 13., 13.])
