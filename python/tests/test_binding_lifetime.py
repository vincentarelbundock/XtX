"""A prepared step keeps only inputs reachable by a selectable result."""
import gc
import weakref

import numpy as np
import pytest

import XtX
from XtX import _groups, _prepared


@pytest.fixture(autouse=True)
def one_thread():
    previous = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**previous)


def _scores(X, b, y, z, u):
    return dict(other=X.T @ (z + 1), score=X.T @ (y + X @ b + u))


def _meat(score):
    return dict(V=score.T @ score)


@pytest.mark.parametrize("source", ["direct", "owned", "extra"])
def test_second_stage_releases_orders_and_unreachable_inputs(monkeypatch, source):
    x = np.arange(8.).reshape(4, 2)
    d = XtX.from_array(x)[::-1]
    d.index = np.array(["a", "b", "c", "d"], dtype=object)
    groups = XtX.design_groups(d, {"a": [0, 1, 0, 1], "b": [2, 1, 2, 1]})
    y, z = np.arange(4.), np.full(4, np.nan)
    released = [weakref.ref(d), weakref.ref(groups)]
    snapshot = _groups._RowOrder.snapshot
    freeze = _prepared._freeze
    dormant = []

    def record_order(order):
        detached = snapshot(order)
        released.extend([weakref.ref(detached.index), weakref.ref(detached.selection)])
        return detached

    def record_buffer(a):
        result = freeze(a)
        if a is z:
            dormant.append(weakref.ref(result))
        return result

    monkeypatch.setattr(_groups._RowOrder, "snapshot", record_order)
    monkeypatch.setattr(_prepared, "_freeze", record_buffer)
    if source == "owned":
        owner = XtX.design_own(d, fixed={"z": z, "y": y})
        fixed = None
    elif source == "extra":
        owner = XtX.design_own(d, fixed={"y": y})
        fixed = {"z": z}
    else:
        owner = d
        fixed = {"z": z, "y": y}
    step = XtX.design_prepare(_scores, owner, fixed=fixed, rows="u", by=groups, then=_meat)
    assert groups._labels is None
    assert len(dormant) == int(source == "owned")
    del owner, d, groups
    gc.collect()
    assert all(ref() is None for ref in released + dormant)

    b, u = np.array([2., -1.]), np.array([-1., 0., 1., 0.])
    a = x[::-1]
    v = y + a @ b + u
    expected = np.stack([a[j::2].T @ v[j::2] for j in (0, 1)])
    y[:] = np.nan
    np.testing.assert_array_equal(step(b=b, u=u)["V"], expected.T @ expected)


@pytest.mark.parametrize("z", [np.ones(3), np.ones((4, 1)), ["bad"] * 4])
def test_unreachable_fixed_column_is_still_checked(z):
    plan = XtX.design_compile(_scores, fixed=("z", "y"), rows="u")
    with pytest.raises(ValueError, match="Input 'z'"):
        plan.bind(np.ones((4, 1)), fixed={"y": np.ones(4), "z": z}, by=[1, 2, 1, 2], then=_meat)


def test_output_selection_can_use_other_fixed_inputs_later():
    x = np.arange(4.)[:, None]
    z = np.ma.array(np.ones(4), mask=[True, False, False, False])
    groups = XtX.design_groups(x, {"id": np.array(["a", "b", "a", "b"], dtype=object)})
    plan = XtX.design_compile(_scores, fixed=("z", "y"), rows="u")
    step = plan.bind(x, fixed={"y": np.ones(4), "z": z}, by=groups)
    z.mask[:] = False
    result = step(b=[0.], u=np.zeros(4), outputs="score")
    np.testing.assert_array_equal(result["score"], [[2.], [4.]])
    result["keys"][:] = "edited"
    np.testing.assert_array_equal(step(b=[0.], u=np.zeros(4), outputs="score")["keys"], ["a", "b"])
    with pytest.raises(ValueError, match="non-finite"):
        step(b=[0.], u=np.zeros(4), outputs="other")
