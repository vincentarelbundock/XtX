"""Storage reuse requires proof of both membership and row alignment."""

import pickle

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
