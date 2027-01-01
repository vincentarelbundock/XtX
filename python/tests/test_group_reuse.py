"""Storage reuse requires proof of both membership and row alignment."""

import pickle
from dataclasses import dataclass, replace

import numpy as np
import pytest

import XtX
from XtX import _groups


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def _score(X, u):
    return dict(score=X.T @ u)


def test_only_unchanged_immutable_membership_shares_storage():
    X = XtX.from_blocks([dict(names=["a", "b", "c"], codes=[2, 0, 1, 0])], n=4)
    partition, = X._structure.buffers.values()
    codes = partition.array
    g = XtX.design_groups(X, codes)
    assert np.shares_memory(g.codes, codes)
    np.testing.assert_array_equal(g.codes, [3, 1, 2, 1])
    np.testing.assert_array_equal(g.T @ X, np.diag([2, 1, 1]))

    # Removing a level changes the coding even for an owned input.
    subset = X[[0, 1, 3]]
    partial, = subset._structure.buffers.values()
    h = XtX.design_groups(subset, partial.array)
    assert not np.shares_memory(h.codes, partial.array)
    np.testing.assert_array_equal(h.codes, [2, 1, 1])
    np.testing.assert_array_equal(h.T @ subset, [[2, 0, 0], [0, 0, 1]])

    # Read-only views can have writable siblings.
    raw = codes.copy()
    view = raw.view()
    view.flags.writeable = False
    separate = XtX.design_groups(X, view)
    raw[:] = 1
    np.testing.assert_array_equal(separate.codes, [3, 1, 2, 1])


def test_bound_vector_reuses_bytes_without_sharing_descriptor():
    X = np.array([[2.], [3.], [5.]])
    codes = np.frombuffer(np.array([1, 2, 1], dtype=np.int32).tobytes(), dtype=np.int32)
    step = XtX.design_compile(_score, coefficients=None, rows="u").bind(X, by=codes)
    codes.dtype = np.int16
    np.testing.assert_array_equal(step(u=np.ones(3))["score"], [[7.], [3.]])


def test_group_rebind_shares_only_private_snapshots(monkeypatch):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"x": [3., 4., 5.]}, index=list("abc"))
    X = XtX.from_array(frame)
    g = XtX.design_groups(frame, {"id": np.array(["a", "b", "a"], dtype=object), "year": [2, 1, 2]})
    plan = XtX.design_compile(_score, coefficients=None, rows="u")
    owned = XtX.design_own(X)
    step = plan.bind(owned, by=g)
    first = step(u=np.ones(3))
    first["keys"][0] = None
    g.levels["id"][0] = "changed"

    def unexpected(*args):
        pytest.fail("repeated binding scanned rows or rebuilt labels")

    with monkeypatch.context() as patch:
        patch.setattr(_groups, "_check_order", unexpected)
        patch.setattr(_groups, "_group_labels", unexpected)
        again = plan.bind(owned, by=g)
    result = again(u=np.ones(3))
    assert result["keys"].tolist() == [("a", 2), ("b", 1)]
    np.testing.assert_array_equal(result["score"], [[8.], [4.]])
    np.testing.assert_array_equal(g.levels["id"], ["a", "b"])

    X.index = X.index[::-1]
    for by in (g, pickle.loads(pickle.dumps(g))):
        with pytest.raises(ValueError, match="row"):
            plan.bind(X, by=by)
        with pytest.raises(ValueError, match="row"):
            by.T @ X
        np.testing.assert_array_equal(plan.bind(owned, by=by)(u=np.ones(3))["score"], [[8.], [4.]])


def test_factor_name_can_point_to_new_membership():
    pd = pytest.importorskip("pandas")
    from _frames import design_matrix

    frame = pd.DataFrame({"f": list("abb")})
    X = design_matrix("~ f", frame)
    first = XtX.design_groups(X, "f")
    frame["f"] = list("bab")
    second = XtX.design_groups(frame, "f")
    np.testing.assert_array_equal(XtX.design_groups(X, "f").codes, [1, 2, 2])
    np.testing.assert_array_equal(first.codes, [1, 2, 2])
    np.testing.assert_array_equal(second.codes, [2, 1, 2])
    np.testing.assert_array_equal(second.T @ X, [[1., 1.], [2., 1.]])


@dataclass(order=True, unsafe_hash=True)
class _Label:
    value: int


class _IdentityHash(_Label):
    __hash__ = object.__hash__


@pytest.mark.parametrize("label", [object(), _IdentityHash(1)])
def test_labels_must_keep_equality_and_hash_when_copied(label):
    X = np.eye(2)
    key = np.array([label, label], dtype=object)
    with pytest.raises(ValueError, match="equality and hashes"):
        XtX.design_groups(X, key)
    with pytest.raises(ValueError, match="equality and hashes"):
        XtX.design_compile(_score, coefficients=None, rows="u").bind(X, by=key)


def test_identity_only_pandas_index_is_rejected_during_snapshot():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"x": [1., 2.]}, index=[object(), object()])
    with pytest.raises(ValueError, match="equality and hashes"):
        XtX.design_groups(frame, [1, 2])
    with pytest.raises(ValueError, match="equality and hashes"):
        XtX.design_own(XtX.from_array(frame))


def test_mutable_keys_are_detached_at_capture_and_result_boundaries():
    X = np.array([[1.], [2.], [4.]])
    key = np.array([_Label(2), _Label(1), _Label(2)])
    g = XtX.design_groups(X, {"id": key})
    np.testing.assert_array_equal(XtX.design_groups(X, key, levels=g.levels).codes, g.codes)
    pair = XtX.design_groups(X, {"id": key, "year": [3, 4, 3]})
    plan = XtX.design_compile(_score, coefficients=None, rows="u")
    vector = plan.bind(X, by=key)
    single = plan.bind(X, by=g)
    composite = plan.bind(X, by=pair)
    u = np.ones(3)

    key[0].value = 99
    g.levels["id"][0].value = 98
    XtX.design_statistic(X, "sum", by=g).index[0].value = 97
    for step in (single, vector):
        step(u=u)["keys"][0].value = 96
        result = step(u=u)
        assert result["keys"].tolist() == [_Label(1), _Label(2)]
        np.testing.assert_array_equal(result["score"], [[2.], [5.]])
    composite(u=u)["keys"][1][0].value = 95
    assert composite(u=u)["keys"].tolist() == [(_Label(1), 4), (_Label(2), 3)]
    assert g.levels["id"].tolist() == [_Label(1), _Label(2)]


def test_alignment_snapshots_detach_python_objects():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"x": [1., 2.]}, index=[_Label(1), _Label(2)])
    X = XtX.from_array(frame)
    g = XtX.design_groups(X, [1, 2])
    owned = XtX.design_own(X)
    plan = XtX.design_compile(_score, coefficients=None, rows="u")
    X.index[0].value = 3
    with pytest.raises(ValueError, match="row"):
        plan.bind(X, by=g)
    with pytest.raises(ValueError, match="row"):
        plan.bind(owned, by=XtX.design_groups(X, [1, 2]))
    np.testing.assert_array_equal(plan.bind(owned, by=g)(u=np.ones(2))["score"], [[1.], [2.]])


@pytest.mark.parametrize("origin", [object(), b"short", bytearray(16)])
def test_restore_rejects_obsolete_row_origins(origin):
    X = XtX.from_array(np.eye(3))[[2, 0]]
    g = XtX.design_groups(X, [1, 2])
    g._orders = (replace(g._orders[0], origin=origin),)
    with pytest.raises(ValueError, match="grouping layout"):
        pickle.loads(pickle.dumps(g))
    X._row_origin = origin
    with pytest.raises(ValueError, match="design layout"):
        pickle.loads(pickle.dumps(X))


def test_separate_pickle_retains_origin_and_rebuilds_group_state():
    X = XtX.from_array(np.arange(5.)[:, None])
    selected = X[[0, 2, 4]]
    g = XtX.design_groups(selected, [2, 1, 2])
    plan = XtX.design_compile(_score, coefficients=None, rows="u")
    plan.bind(selected, by=g)
    restored = pickle.loads(pickle.dumps(g))
    assert restored._aligned is restored._counts is restored._complete is restored._labels is None
    assert not restored._orders[0].selection.flags.writeable
    np.testing.assert_array_equal(restored.counts, [1, 2])
    np.testing.assert_array_equal(restored.T @ pickle.loads(pickle.dumps(selected)), [[2.], [4.]])
    for other in (X[[0, 1, 4]], pickle.loads(pickle.dumps(X[[4, 2, 0]]))):
        with pytest.raises(ValueError, match="row"):
            restored.T @ other
        with pytest.raises(ValueError, match="row"):
            plan.bind(other, by=restored)
