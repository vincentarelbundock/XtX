"""Column partitions and borrowed panels must keep each group's row order."""
import numpy as np
import pytest

import XtX
from XtX import _core


def test_borrowed_panels_and_strided_fallback():
    rng = np.random.default_rng(72)
    raw = np.asfortranarray(rng.normal(size=(8199, 33)))
    raw.flags.writeable = False
    g = rng.integers(1, 7, len(raw), dtype=np.int32)

    def reduce(x, workers):
        state = _core.stat_new("var", 7, x.shape[1], workers)
        result = None
        while result is None:
            for i in range(0, len(x), 4096):
                panel = x[i:i + 4096]
                _core.stat_add(state, len(panel), g[i:i + len(panel)], panel, None)
            result = _core.stat_next(state)
        return result

    for x in (raw[:, ::2], raw[:, ::-2], raw[::2], raw.astype(">f8")):
        expected = reduce(np.asfortranarray(x, dtype=np.float64), 1)
        np.testing.assert_array_equal(reduce(x, 4), expected)
        for code in range(1, 7):
            group = x[g[:len(x)] == code]
            np.testing.assert_allclose(expected[code - 1], np.var(group, axis=0, ddof=1), rtol=1e-13)
        assert np.isnan(expected[-1]).all()


def test_frequency_retries_and_bound_expansion(monkeypatch):
    # Exactly representable differences, with both scaling directions and
    # nonfinite rows that have zero frequency.
    n = 8197
    i = np.arange(n)
    x = np.where(i % 2, -1., 1.)
    codes = (i % 13).astype(np.uint32)
    D = XtX.from_blocks([
        dict(names=["1"]),
        dict(names=["tiny"], values=[x * 1e-180]),
        dict(names=["huge"], values=[x * 1e160]),
        dict(names=["offset"], values=[1e15 + x]),
        dict(names=[f"level{k}" for k in range(13)], codes=codes, positions=list(range(13))),
    ], n=n)
    w = i % 4
    by = i % 3
    groups = XtX.design_groups(D, by)
    calls = []
    fill = _core.fill

    def counted(*args):
        calls.append(1)
        return fill(*args)

    monkeypatch.setattr(_core, "fill", counted)
    old = XtX.options(threads=1)
    try:
        serial = XtX.design_statistic(D, "sd", by=groups, weights=w)
        assert len(calls) == 1
        XtX.options(threads=4)
        parallel = XtX.design_statistic(D, "sd", by=groups, weights=w)
        np.testing.assert_array_equal(parallel, serial)
        expected = np.array([np.std(np.repeat(x[by == k], w[by == k]), ddof=1) for k in range(3)])
        np.testing.assert_allclose(np.asarray(parallel)[:, 1:4], expected[:, None] * [1e-180, 1e160, 1.],
                                   rtol=1e-14, atol=0.)
        data = np.asarray(D).copy()
        data[w == 0] = np.nan
        np.testing.assert_array_equal(XtX.design_statistic(data, "sd", by=by, weights=w), serial)
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("n", [0, 1])
def test_tiny_reductions(n):
    x = np.zeros((n, 17))
    assert np.isnan(XtX.design_statistic(x, "var")).all()
    np.testing.assert_array_equal(XtX.design_statistic(x, "nobs"), np.full(17, n))


def test_unaligned_matrix_conversion_stays_bounded():
    from XtX._statistics import _chunks

    p = 17
    n = _core.block_rows(p) + 1
    data = bytearray(8 * n * p + 1)
    x = np.ndarray((n, p), dtype="f8", order="F", buffer=data, offset=1)
    assert x.flags.f_contiguous and not x.flags.aligned
    blocks = list(_chunks(XtX.from_array(x)))
    assert sum(stop - start for start, stop, _ in blocks) == n
    assert max(block.size for _, _, block in blocks) <= 2**20


def test_factor_moments_without_expansion(monkeypatch):
    from fractions import Fraction
    from XtX import _statistics

    k = np.arange(8195)
    by = np.minimum(k // 4097, 2)
    levels = np.where(by == 0, 1, k % 7)
    x = 2.**48 + (k % 5)
    d = XtX.from_blocks([
        dict(names=["1"]),
        dict(names=["one", "six"], codes=levels, positions=[1, 6]),
        dict(names=["slope"], codes=levels, positions=[1], values=[x]),
    ], n=len(k))

    # Exact integer moments before the final division, including the group
    # where all observations have the same level and the offset cancels.
    cols = (np.ones_like(k), levels == 1, levels == 6, (levels == 1) * x)

    def variance(v):
        a = list(map(int, v))
        n = len(a)
        return float(Fraction(n * sum(z*z for z in a) - sum(a)**2, n*(n-1))) if n > 1 else np.nan

    def expanded(_):
        pytest.fail("Mapped columns should not be expanded")

    monkeypatch.setattr(_statistics, "_chunks", expanded)
    old = XtX.options(threads=1)
    try:
        expected = [[variance(z[by == g]) for z in cols] for g in range(3)]
        for threads in (1, 4):
            XtX.options(threads=threads)
            for stat, want in (("var", expected), ("sd", np.sqrt(expected))):
                out = XtX.design_statistic(d, stat, by=by)
                np.testing.assert_allclose(out.values, want, rtol=1e-15, atol=0.)
            np.testing.assert_allclose(XtX.design_statistic(d, "var"),
                                       [variance(z) for z in cols], rtol=1e-15, atol=0.)
    finally:
        XtX.options(**old)
