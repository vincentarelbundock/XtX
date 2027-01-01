"""Statistics can borrow native columns and share unpresented grouping keys."""
import gc
import weakref

import numpy as np
import pytest

import XtX
from XtX import _core, _groups


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("block", [False, True])
def test_statistic_borrows_whole_native_columns(monkeypatch, block):
    i = np.arange(_core.DENSE_CHUNK + 17)
    a = np.asfortranarray(np.column_stack((i % 7 - 3, i % 9 - 4)), dtype=float)
    if block:
        d = XtX.from_blocks([dict(names=["a", "b"], values=[a[:, 0], a[:, 1]])], n=len(i))
    else:
        d = XtX.from_array(a)
    matrix = d._matrix_view()
    groups = XtX.design_groups(d, i % 13)
    w = i % 4
    # Scaled designs take the bounded panel route. Neither grouping nor
    # frequency weights should change the update order between routes.
    panels = XtX.design_statistic(d * 1., "var", by=groups, weights=w)
    original = _core.stat_add
    sizes = []

    def record(state, n, codes, x, weights):
        assert x is not matrix and np.shares_memory(x, matrix)
        sizes.append(n)
        return original(state, n, codes, x, weights)

    monkeypatch.setattr(_core, "stat_add", record)
    result = XtX.design_statistic(d, "var", by=groups, weights=w)
    assert len(sizes) >= 2 and set(sizes) == {len(i)}
    np.testing.assert_array_equal(result.values, panels.values)
    for k in range(13):
        mask = i % 13 == k
        ref = np.repeat(a[mask], w[mask], axis=0).var(axis=0, ddof=1)
        np.testing.assert_allclose(result.values[k], ref, rtol=1e-12)


@pytest.mark.parametrize("kind", ["unaligned", "row_major", "swapped", "unaligned_weights"])
def test_conversion_stays_panel_bounded(monkeypatch, kind):
    limit = min(_core.DENSE_CHUNK, _core.block_rows(2))
    n = limit + 1
    w = None
    if kind == "unaligned_weights":
        a = np.empty((n, 2), order="F")
        w = np.ndarray(n, dtype="f8", buffer=bytearray(n * 8 + 1), offset=1)
        w.fill(1.)
    elif kind == "unaligned":
        a = np.ndarray((n, 2), dtype="f8", order="F", buffer=bytearray(n * 16 + 1), offset=1)
    elif kind == "swapped":
        a = np.empty((n, 2), dtype=np.dtype("f8").newbyteorder("S"), order="F")
    else:
        a = np.empty((n, 2))
    a[:] = [1., 2.]
    original = _core.stat_add
    sizes = []

    def record(state, n, codes, x, weights):
        sizes.append(n)
        return original(state, n, codes, x, weights)

    monkeypatch.setattr(_core, "stat_add", record)
    result = XtX.design_statistic(XtX.Design(dense=a), "var", weights=w)
    np.testing.assert_array_equal(result, [0., 0.])
    assert max(sizes) <= limit


def test_results_detach_labels_on_first_presentation(monkeypatch):
    d = XtX.from_array(np.arange(4.)[:, None])
    groups = XtX.design_groups(d, {"id": np.array(["a", "b", "a", "b"], dtype=object)})
    refs = weakref.ref(d), weakref.ref(groups)
    original = _groups._level_snapshot
    calls = []

    def record(levels):
        calls.append(1)
        return original(levels)

    monkeypatch.setattr(_groups, "_level_snapshot", record)
    sums = XtX.design_statistic(d, "sum", by=groups)
    var = XtX.design_statistic(d, "var", by=groups)
    np.testing.assert_array_equal(sums.to_numpy(), [[2.], [4.]])
    np.testing.assert_array_equal(var.values, [[2.], [2.]])
    del groups, d
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert not calls

    keys = sums.levels
    assert sums.levels is keys
    assert list(sums.index) == ["a", "b"] and len(calls) == 1
    keys["id"][0] = "edited"
    assert list(var.index) == ["a", "b"] and len(calls) == 2
