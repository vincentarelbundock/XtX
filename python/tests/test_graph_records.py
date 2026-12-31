"""Graph-local operation records and array descriptions."""
import numpy as np

import XtX
from XtX import _core


def test_plan_refreshes_operand_headers():
    a = np.arange(24.).reshape(6, 4)
    d = XtX.from_array(a)
    y = np.arange(6.)
    with XtX.design_fuse() as f:
        outputs = [d.T @ y, d.sum()]

        def panel():
            return "panel" in dict(f._plan(f._state(outputs))[1])

        assert panel()
        # Keep the allocation and identity. The shape used to be frozen
        # when recording the operation.
        y.resize((3, 2), refcheck=False)
        assert not panel()
        y.resize(6, refcheck=False)
        assert panel()
        score, sums = f.compute(outputs)
        np.testing.assert_allclose(score, a.T @ y)
        np.testing.assert_allclose(sums, a.sum(axis=0))


def test_reuse_graph_on_declined_panel(monkeypatch):
    a = np.arange(24.).reshape(6, 4)
    d = XtX.from_array(a)
    y = np.arange(6.)
    y[-1] = np.nan
    plans = []
    plan = _core.plan

    def observe(records, state, outside, values):
        plans.append((id(records), tuple(records), id(values), tuple(state)))
        return plan(records, state, outside, values)

    monkeypatch.setattr(_core, "plan", observe)
    with XtX.design_fuse() as f:
        score, sums = f.compute([d.T @ y, d.sum()])
        assert len(plans) >= 2
        assert plans[0][:3] == plans[1][:3]
        assert plans[0][3] != plans[1][3]
        assert np.isnan(score).all()
        np.testing.assert_allclose(sums, a.sum(axis=0))
        # Append after a retry and ask for new values.
        np.testing.assert_allclose(f.compute(np.diag(d.T @ d)), np.diag(a.T @ a))
        calls = len(plans)
    assert len(plans) == calls  # all results were collected explicitly


def test_nested_dependencies_and_mutable_scalars():
    a = np.arange(4.)
    x = np.array(2.)
    with XtX.design_fuse() as f:
        value = f.input(a)
        first, second = value + x, value + x
        assert first is not second
        result = f.compute({"nested": ([first, second], np.concatenate([first, second]))})
    np.testing.assert_array_equal(result["nested"][1], np.tile(a + x, 2))
