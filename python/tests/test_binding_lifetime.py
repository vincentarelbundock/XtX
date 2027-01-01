"""A prepared step keeps only inputs reachable by a selectable result."""
import gc
import pickle
import weakref
from dataclasses import dataclass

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
    released = [weakref.ref(d), weakref.ref(groups), weakref.ref(d.index), weakref.ref(d._row_selection)]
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


@dataclass(unsafe_hash=True)
class _IndexKey:
    number: int


def _total(X):
    return dict(G=X.T @ X)


def test_direct_bind_rechecks_live_pandas_labels_without_retaining_them(monkeypatch):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"x": [1., 2., 3.]}, index=[_IndexKey(i) for i in range(3)])
    design = XtX.from_array(frame)
    groups = XtX.design_groups(design, [1, 1, 2])
    owner = XtX.design_own(design)
    plan = XtX.design_compile(_total, coefficients=None)

    def unexpected(*args):
        pytest.fail("a direct binding copied its observation labels")

    monkeypatch.setattr(_groups._RowOrder, "snapshot", unexpected)
    plain = plan.bind(design)
    step = plan.bind(design, by=groups)
    assert groups._aligned is None
    # Mutating an object inside an Index leaves the Index identity unchanged.
    design.index[0].number = 10
    with pytest.raises(ValueError, match="row"):
        plan.bind(design, by=groups)
    np.testing.assert_array_equal(plain()["G"], [[14.]])
    np.testing.assert_array_equal(step()["G"][:, 0, 0], [5., 9.])
    np.testing.assert_array_equal(plan.bind(owner, by=groups)()["G"], step()["G"])


def _joint(X, Z):
    return dict(G=X.T @ Z)


def test_independent_live_indexes_recheck_duplicate_labels():
    pd = pytest.importorskip("pandas")
    index = pd.Index([_IndexKey(1), _IndexKey(2)])
    left, right = (XtX.from_array(np.ones((2, 1))) for _ in range(2))
    left.index = right.index = index
    plan = XtX.design_compile(_joint, designs=("X", "Z"), coefficients=None)
    sources = {"X": left, "Z": right}
    assert index.is_unique  # populate the pandas cache before mutation
    step = plan.bind(sources)
    index[1].number = 1
    with pytest.raises(ValueError, match="duplicate"):
        plan.bind(sources)
    np.testing.assert_array_equal(step()["G"], [[2.]])


@pytest.mark.parametrize("view", ["design", "selection", "combination"])
def test_pickle_omits_generated_display_positions(view):
    d = XtX.from_blocks([dict(names=["one"])], n=12)
    x = d if view == "design" else d[:, [0, 0]] if view == "selection" else d + d
    before = pickle.dumps(x)
    positions = x.index
    payload = pickle.dumps(x)
    assert payload == before
    assert x.index is positions
    restored = pickle.loads(payload)
    assert "index" not in vars(restored)
    np.testing.assert_array_equal(restored.index, np.arange(12))
    assert not restored.index.flags.writeable


def test_pickle_preserves_selected_positions_and_explicit_replacement():
    d = XtX.from_blocks([dict(names=["one"])], n=5)
    generated = d.index
    gathered = pickle.loads(pickle.dumps(d[[4, 0, 4]]))
    assert gathered._labels is None
    np.testing.assert_array_equal(gathered.index, [4, 0, 4])
    assert not gathered.index.flags.writeable

    d.index = generated.copy()
    restored = pickle.loads(pickle.dumps(d))
    assert restored._labels is restored.index
    np.testing.assert_array_equal(restored.index, generated)
    other = XtX.from_array(np.ones((5, 1)))
    other.index = np.arange(5)[::-1]
    with pytest.raises(ValueError, match="row"):
        XtX.column_stack([restored, other])
