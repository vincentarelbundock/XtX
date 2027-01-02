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
    w = (i % 4).astype(float)
    # Scaled designs take the bounded panel route. Neither grouping nor
    # frequency weights should change the update order between routes.
    panels = XtX.design_statistic(d * 1., "var", by=groups, weights=w)
    original = _core.stat_dense
    calls = []

    def record(x, stat, codes, G, weights, threads):
        assert x is not matrix and np.shares_memory(x, matrix)
        assert np.shares_memory(weights, w)
        calls.append((stat, G, threads))
        return original(x, stat, codes, G, weights, threads)

    monkeypatch.setattr(_core, "stat_dense", record)
    monkeypatch.setattr(_core, "stat_new", lambda *args: pytest.fail("Unexpected streamed accumulator"))
    result = XtX.design_statistic(d, "var", by=groups, weights=w)
    assert calls == [("var", 13, 1)]
    np.testing.assert_array_equal(result.values, panels.values)
    for k in range(13):
        mask = i % 13 == k
        ref = np.repeat(a[mask], w[mask].astype(int), axis=0).var(axis=0, ddof=1)
        np.testing.assert_allclose(result.values[k], ref, rtol=1e-12)


def test_dense_columns_match_streaming_with_retries_and_empty_groups():
    i = np.arange(8195)
    x = np.where(i % 2, -1., 1.)
    a = np.asfortranarray(np.column_stack((x, x * 1e-180, x * 1e160, 1e15 + x, i % 5)))
    a[0] = [np.nan, np.inf, -np.inf, 3., -0.]
    a.flags.writeable = False
    codes = (1 + i % 3).astype(np.int32)
    for stat in ("min", "max", "nobs", "varying", "var", "sd"):
        w = (i % 4).astype(float) if stat in ("var", "sd") else None
        state = _core.stat_new(stat, 4, a.shape[1], 1)
        expected = None
        while expected is None:
            for start in range(0, len(i), 1000):
                sl = slice(start, start + 1000)
                _core.stat_add(state, len(a[sl]), codes[sl], a[sl], None if w is None else w[sl])
            expected = _core.stat_next(state)
        for threads in (1, 4):
            got = _core.stat_dense(a, stat, codes, 4, w, threads)
            np.testing.assert_array_equal(got, expected)


def test_native_statistic_validates_inputs():
    a = np.ones((3, 2), order="F")
    for bad in (a.ravel(), a.T, a.astype(np.int32), a.astype(np.dtype("f8").newbyteorder("S"))):
        with pytest.raises(ValueError, match="matrix"):
            _core.stat_dense(bad, "var", None, 1, None, 1)
    for bad in (np.ones(2), np.ones((3, 1)), np.ones(3, dtype=np.int32)):
        with pytest.raises(ValueError, match="weight"):
            _core.stat_dense(a, "sd", None, 1, bad, 1)
    with pytest.raises(ValueError, match="group count"):
        _core.stat_dense(a, "var", None, 0, None, 1)
    for bad in (np.ones(2, dtype=np.int32), np.ones(3), np.ones((3, 1), dtype=np.int32)):
        with pytest.raises(ValueError, match="group index"):
            _core.stat_dense(a, "max", bad, 1, None, 1)
    for invalid in (0, 3):
        with pytest.raises(RuntimeError, match="group index"):
            _core.stat_dense(a, "max", np.array([1, invalid, 2], np.int32), 2, None, 1)


@pytest.mark.parametrize("kind", ["unaligned", "row_major", "integer", "swapped", "unaligned_weights", "declined"])
@pytest.mark.parametrize("raw", [False, True])
def test_conversion_stays_panel_bounded(monkeypatch, kind, raw):
    limit = min(_core.DENSE_CHUNK, _core.block_rows(2))
    n = limit + 1
    w = None
    if kind == "unaligned_weights":
        a = np.empty((n, 2), order="F")
        w = np.ndarray(n, dtype="f8", buffer=bytearray(n * 8 + 1), offset=1)
        w.fill(1.)
    elif kind == "declined":
        # Simulate a dense result that exceeds the native scratch budget.
        a = np.empty((n, 2), order="F")
        monkeypatch.setattr(_core, "stat_dense", lambda *args: None)
    elif kind == "unaligned":
        a = np.ndarray((n, 2), dtype="f8", order="F", buffer=bytearray(n * 16 + 1), offset=1)
    elif kind == "swapped":
        a = np.empty((n, 2), dtype=np.dtype("f8").newbyteorder("S"), order="F")
    elif kind == "integer":
        a = np.empty((n, 2), dtype=np.int32, order="F")
    else:
        a = np.empty((n, 2))
    a[:] = [1., 2.]
    original = _core.stat_add
    sizes = []

    def record(state, n, codes, x, weights):
        assert np.shares_memory(x, a)
        sizes.append(n)
        return original(state, n, codes, x, weights)

    monkeypatch.setattr(_core, "stat_add", record)
    result = XtX.design_statistic(a if raw else XtX.Design(dense=a), "var", weights=w)
    np.testing.assert_array_equal(result, [0., 0.])
    assert max(sizes) <= limit


@pytest.mark.parametrize("width, expected", [(0, [1] * 5), (2, [2, 2, 1])])
def test_streamed_state_respects_column_budget(monkeypatch, width, expected):
    # Exercise the real budget calculation without allocating the large result.
    assert _core.stat_width("var", 6_000_000, 6_000_000, 8, 1) == 0
    # Six columns fit (8 bytes of shared counts and 41 per column per group).
    for workers in (1, 2, 8):
        assert _core.stat_width("var", 1_000_000, 1_000_000, 8, workers) == 6
    a = np.asfortranarray(np.arange(60.).reshape(12, 5) ** 2)
    by = np.arange(12) % 3
    w = np.arange(12) % 4
    sizes = []
    new = _core.stat_new

    def record(stat, G, p, threads):
        sizes.append(p)
        return new(stat, G, p, threads)

    monkeypatch.setattr(_core, "stat_dense", lambda *args: None)
    monkeypatch.setattr(_core, "stat_width", lambda *args: width)
    monkeypatch.setattr(_core, "stat_new", record)
    result = XtX.design_statistic(a, "var", by=by, weights=w)
    assert sizes == expected
    for k in range(3):
        rows = by == k
        ref = np.repeat(a[rows], w[rows], axis=0).var(axis=0, ddof=1)
        np.testing.assert_allclose(result.values[k], ref, rtol=1e-14)


@pytest.mark.parametrize("stat", ["var", "sd"])
@pytest.mark.parametrize("order", ["F", "C"])
def test_overflowing_group_frequency(stat, order):
    a = np.array([[0., 1.], [2., 3.], [1., 0.]], order=order)
    with pytest.raises(RuntimeError, match="(?i)frequency"):
        XtX.design_statistic(a, stat, by=[0, 1, 0], weights=[2.**1023, 1., 2.**1023])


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
