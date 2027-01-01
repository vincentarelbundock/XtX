"""Save the program and data, then bind them again in the receiving process."""

import gc
import pickle
import weakref

import numpy as np
import pytest

import XtX


@pytest.fixture(autouse=True)
def one_thread():
    previous = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**previous)


def _score(X, y):
    return dict(score=X.T @ y)


def _indicators():
    return XtX.from_blocks([dict(names=["left", "right"], codes=[0, 1, 0])], n=3)


@pytest.mark.parametrize("storage", ["array", "dense", "indicators"])
def test_rebind_saved_program_and_inputs(storage):
    X = np.eye(2)[[0, 1, 0]]
    if storage == "dense":
        X = XtX.from_array(X)
    elif storage == "indicators":
        X = _indicators()
    y = np.array([3., -2., 4.])
    plan = XtX.design_compile(_score, coefficients=None, fixed="y")
    owned = XtX.design_own(X, {"y": y})
    step = plan.bind(owned)
    np.testing.assert_array_equal(step()["score"], [7., -2.])
    for item in (owned, step):
        for protocol in (0, pickle.HIGHEST_PROTOCOL):
            with pytest.raises(TypeError, match="cannot be pickled"):
                pickle.dumps(item, protocol=protocol)

    restored, matrix, target = pickle.loads(pickle.dumps((plan, X, y)))
    assert "_layout" not in vars(restored)
    if storage == "indicators":
        assert not matrix._cache
        assert all(buf.scan is None for buf in matrix._structure.buffers.values())
    rebound = restored.bind(XtX.design_own(matrix, {"y": target}))
    target[:] = np.nan
    np.testing.assert_array_equal(rebound()["score"], [7., -2.])
    if storage == "indicators":
        assert restored._layout is not plan._layout


def test_old_structured_snapshot_cannot_bypass_capture(monkeypatch):
    owned = XtX.design_own(_indicators())
    # Reproduce the old default slots pickle, which skipped __init__ on load.
    with monkeypatch.context() as old:
        old.setattr(type(owned), "__getstate__", object.__getstate__)
        payload = pickle.dumps(owned)
    with pytest.raises(TypeError, match="cannot be restored"):
        pickle.loads(payload)


def test_owned_rows_do_not_pin_borrowed_inputs():
    X, y = np.eye(2), np.array([1., -2.])
    original = weakref.ref(X), weakref.ref(y)
    owned = XtX.design_own(X, {"y": y})
    del X, y
    gc.collect()
    assert all(ref() is None for ref in original)
    step = XtX.design_prepare(_score, owned, coefficients=None)
    np.testing.assert_array_equal(step()["score"], [1., -2.])


def test_remote_binding_needs_a_live_connection():
    duckdb = pytest.importorskip("duckdb")
    from _frames import design_matrix

    with duckdb.connect(config={"threads": "1"}) as con:
        con.execute("CREATE TABLE obs AS SELECT 2.0::DOUBLE AS x, 3.0::DOUBLE AS y")
        X = design_matrix("~ 0 + x", con, table="obs")
        step = XtX.design_prepare(_score, X, coefficients=None, fixed={"y": "y"})
        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(step)
        np.testing.assert_array_equal(step()["score"], [6.])


def test_raw_group_codes_are_frozen_once_at_binding(monkeypatch):
    execute = XtX._core.tile_expr
    seen = []

    def record(*args):
        seen.append(args[5])
        return execute(*args)

    key = np.array([2, 1, 2])
    step = XtX.design_prepare(_score, _indicators(), coefficients=None, rows="y", by=key)
    key[:] = 1
    monkeypatch.setattr(XtX._core, "tile_expr", record)
    for v in (1., -1.):
        out = step(y=np.array([3., -2., 4.]) * v)
        np.testing.assert_array_equal(out["keys"], [1, 2])
        np.testing.assert_array_equal(out["score"], v * np.array([[0., -2.], [7., 0.]]))
    assert seen[0] is seen[1]
    assert type(seen[0].base) is bytes and not seen[0].flags.writeable
