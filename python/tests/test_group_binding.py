"""One row partition for standalone, ordinary and prepared grouping."""

import gc
import weakref

import numpy as np
import pytest

import XtX


def _scores(X, u):
    return dict(s=X.T @ u, alias=X.T @ u, total=np.sum(u))


def _meat(s, alias):
    return dict(V=s.T @ alias)


def test_raw_group_partition_owns_only_its_keys():
    X = np.arange(8.).reshape(4, 2)
    source = weakref.ref(X)
    key = np.array([2, 1, 2, 1])
    g = XtX.design_groups(X, key)
    key[:] = 0
    with pytest.raises(ValueError):
        g.codes.flags.writeable = True
    means = XtX.design_statistic(X, "mean", by=g)
    np.testing.assert_array_equal(g @ means, [[2., 3.], [4., 5.], [2., 3.], [4., 5.]])
    del X
    gc.collect()
    assert source() is None
    with pytest.raises(ValueError, match="column"):
        XtX.design_groups(np.eye(2), "missing")


def test_group_binding_reuses_codes_and_preserves_declared_levels(monkeypatch):
    X = np.arange(8.).reshape(4, 2)
    u = np.arange(1., 5.)
    levels = np.array([2, 3, 1])
    g = XtX.design_groups(X, [2, 1, 2, 1], levels={"id": levels})
    levels[:] = 0
    np.testing.assert_array_equal(g.counts, [2, 0, 2])
    plan = XtX.design_compile(_scores, coefficients=None, rows="u")
    owned = XtX.design_own(X)
    monkeypatch.setattr(XtX._core, "key_groups", lambda *a: pytest.fail("recoded a grouping"))
    step = plan.bind(owned, by=g)
    final = plan.bind(owned, by=g, then=_meat)
    indicator = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]])
    for v in (u, -u):
        scores = indicator.T @ (X * v[:, None])
        out = step(u=v, outputs=["alias", "s"])
        np.testing.assert_array_equal(out["keys"], [2, 3, 1])
        np.testing.assert_array_equal(out["alias"], scores)
        out["keys"][:] = out["alias"][:] = 0
        np.testing.assert_array_equal(out["s"], scores)
        np.testing.assert_array_equal(final(u=v)["V"], scores.T @ scores)


def test_named_composite_keys_and_index_mismatch():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"firm": pd.Categorical(["a", "b", "b", "a"], categories=["z", "b", "a"]),
                          "year": [2, 1, 2, 2], "x": [4., 7., 3., 2.]}, index=list("abcd"))
    g = XtX.design_groups(frame, ["firm", "year"], lazy=True)
    X = XtX.from_array(frame[["x"]])
    step = XtX.design_prepare(_scores, X, coefficients=None, rows="u", by=g)
    out = step(u=np.ones(4))
    assert out["keys"].tolist() == [("b", 1), ("b", 2), ("a", 2)]
    np.testing.assert_array_equal(out["s"], [[7.], [3.], [6.]])
    with pytest.raises(ValueError, match="row"):
        XtX.design_prepare(_scores, X[::-1], coefficients=None, rows="u", by=g)


def test_alignment_uses_selection_even_without_an_index():
    X = XtX.from_array(np.eye(4))
    g = XtX.design_groups(X[[0, 2, 3]], [1, 1, 2])
    plan = XtX.design_compile(_scores, coefficients=None, rows="u")
    plan.bind(X[[0, 2, 3]], by=g)
    for other in (X, X[[0, 1, 2]], X[[2, 0, 3]]):
        with pytest.raises(ValueError, match="row"):
            plan.bind(XtX.design_own(other), by=g)
        with pytest.raises(ValueError, match="row"):
            g.T @ other
    unmatched = XtX.design_groups(X, [1, 2, 1, 3], levels={"id": [1, 2]})
    with pytest.raises(ValueError, match="without a group"):
        plan.bind(X, by=unmatched)
