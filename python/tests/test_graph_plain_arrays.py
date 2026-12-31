"""Plain dense readers in design_fuse(), including issue #38."""

import numpy as np
import pytest

import XtX
from _graph_checks import assert_float_behavior
from XtX import _core


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("vorder", ["C", "F"])
@pytest.mark.parametrize("all_inputs", [False, True])
def test_plain_dense_readers(order, vorder, all_inputs, monkeypatch):
    rng = np.random.default_rng(38)
    a = np.array(rng.normal(size=(127, 8)), order=order)
    v = np.array(rng.normal(size=(8, 8)), order=vorder)
    y = rng.normal(size=127)
    seen = []
    native = _core.dense_quad

    def stream(x, b, threads):
        assert x is a and b is v
        seen.append("stream")
        return native(x, b, threads)

    monkeypatch.setattr(_core, "dense_quad", stream)
    with XtX.design_fuse() as out:
        x = out.input(a)
        g = x.T @ x
        left = x @ (out.input(v) if all_inputs else v)
        z = left @ x.T
        out.output(norms=np.diag(g), score=x.T @ (out.input(y) if all_inputs else y),
                   variances=np.diag(z))
        stages, steps = out._plan(out._state(out.outputs))
        assert stages[g.number] == stages[left.number] == stages[z.number] == -1
        assert [k for k, _ in steps] == ["panel", "stream", "collect"]
        assert out.outside.values[-1-steps[0][1][0]]._dense is a
    assert seen == ["stream"]
    np.testing.assert_allclose(out["norms"], np.diag(a.T @ a))
    np.testing.assert_allclose(out["score"], a.T @ y)
    np.testing.assert_allclose(out["variances"], np.diag(a @ v @ a.T))
    assert not out["norms"].flags.writeable and not out["variances"].flags.writeable


@pytest.mark.parametrize("order", ["C", "F"])
def test_plain_full_product_is_numpy(order, monkeypatch):
    a = np.array(np.arange(48.).reshape(12, 4), order=order)

    def unexpected(*args):
        pytest.fail("A full Gram needs no scan, conversion or design product")

    monkeypatch.setattr(_core, "safe_product", unexpected)
    monkeypatch.setattr(_core, "gram", unexpected)
    with XtX.design_fuse() as out:
        x = out.input(a)
        g = np.transpose(x) @ x
        out.output(full=g, diag=np.diag(g), transposed=x.T, original=x)
    np.testing.assert_array_equal(out["full"], a.T @ a)
    np.testing.assert_array_equal(out["diag"], np.diag(a.T @ a))
    assert not out["diag"].flags.writeable
    np.testing.assert_array_equal(out["transposed"], a.T)
    np.testing.assert_array_equal(out["original"], a)


def test_plain_input_roles_and_late_values():
    rng = np.random.default_rng(382)
    a = rng.normal(size=(6, 6))
    with XtX.design_fuse() as out:
        x = out.input(a)
        g = x.T @ x
        m = x @ x
        z = m @ x.T
        d = np.diag(g)
        a[1, 3] = 8.
        np.testing.assert_allclose(out.compute(d), np.diag(a.T @ a))
        # A previously projected product can be requested in full later.
        out.output(full=g, left=m, prediction=np.diag(z), solve=np.linalg.solve(x, x))
    np.testing.assert_array_equal(out["full"], a.T @ a)
    np.testing.assert_array_equal(out["left"], a @ a)
    np.testing.assert_allclose(out["prediction"], np.diag(a @ a @ a.T))
    np.testing.assert_allclose(out["solve"], np.linalg.solve(a, a))


@pytest.mark.parametrize("a", [
    np.arange(96.).reshape(12, 8)[:, ::2], np.arange(12.).reshape(4, 3)[::-1],
    np.arange(24, dtype=np.float32).reshape(6, 4), np.ones((4, 2), dtype=bool),
    np.empty((0, 2)), np.empty((4, 0)), np.ones((2, 3, 2)),
])
def test_plain_unsupported_inputs_remain_numpy(a):
    with XtX.design_fuse() as out:
        x = out.input(a)
        g = x.T @ x
        d = np.diag(g)
        assert not out.outside.plain
        if a.ndim != 2:
            with pytest.raises(ValueError):
                out.compute(d)
            return
        got = out.compute(d)
    want = np.diag(a.T @ a)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_plain_changed_metadata_and_warning_modes():
    a = np.arange(12.).reshape(4, 3).copy()
    with XtX.design_fuse() as out:
        x = out.input(a)
        diag = np.diag(x.T @ x)
        a.resize((6, 2), refcheck=False)
        np.testing.assert_array_equal(out.compute(diag), np.diag(a.T @ a))
    with XtX.design_fuse() as out, np.errstate(invalid="raise"):
        x = out.input(a)
        diag = np.diag(x.T @ x)
        a[0, 1] = np.inf  # Only an off-diagonal entry computes 0 * inf.
        assert_float_behavior(lambda: np.diag(a.T @ a), lambda: out.compute(diag))
    with XtX.design_fuse() as out, np.errstate(under="raise"):
        a = np.full((4, 3), 1e-200)
        x = out.input(a)
        assert_float_behavior(lambda: np.diag(a.T @ a), lambda: out.compute(np.diag(x.T @ x)))


def test_deferred_leverage(monkeypatch):
    calls = []
    native = _core.dense_quad

    def stream(*args):
        calls.append(args[0])
        return native(*args)

    monkeypatch.setattr(_core, "dense_quad", stream)
    a = np.random.default_rng(38).normal(size=(71, 5))
    v = np.linalg.inv(a.T @ a)
    with XtX.design_fuse() as out:
        x = out.input(a)
        inv = np.linalg.inv(x.T @ x)
        z = x @ inv @ x.T
        out.output(h=np.diag(z), inv=inv)
        stages, steps = out._plan(out._state(out.outputs))
        assert stages[z.number] == -1 and "stream" in dict(steps)
    assert len(calls) == 1 and calls[0] is a
    np.testing.assert_allclose(out["h"], np.diag(a @ v @ a.T))
    np.testing.assert_allclose(out["inv"], v)

    scale = np.ones_like(v, dtype=np.longdouble)
    with XtX.design_fuse() as out:
        x = out.input(a)
        out.output(h=np.diag(x @ (np.linalg.inv(x.T @ x) * scale) @ x.T))
    expected = np.diag(a @ (v * scale) @ a.T)
    assert out["h"].dtype == expected.dtype
    np.testing.assert_allclose(out["h"], expected)
