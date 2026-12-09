"""The grouping kernels of the C core (core/groups.c) against NumPy and pandas."""

import numpy as np
import pandas as pd
import pytest

from XtX import _core


def test_group_sum_matches_rowsum_bits():
    rng = np.random.default_rng(1)
    n, G = 3000, 40
    codes = rng.integers(1, G + 1, n).astype(np.int32)
    W = np.asfortranarray(np.column_stack([rng.normal(size=n) * 1e8, rng.normal(size=n)]))
    s = _core.group_sum(codes, G, W, 1)
    ref = np.zeros((G, 2))
    for i in range(n):  # row order, as one thread adds
        ref[codes[i] - 1] += W[i]
    assert s.shape == (G, 2)
    assert np.array_equal(s.view(np.int64), ref.view(np.int64))
    assert np.allclose(_core.group_sum(codes, G, W, 4), ref)
    assert _core.group_sum(codes, G, W[:, 0].copy(), 1).shape == (G,)
    with pytest.raises(RuntimeError, match="outside 1..G"):
        _core.group_sum(codes, G - 1, W, 1)


@pytest.mark.parametrize("weighted", [False, True])
def test_crosstabs(weighted):
    rng = np.random.default_rng(2)
    n, Ga = 2000, 30
    a = rng.integers(1, Ga + 1, n).astype(np.int32)
    bs = [rng.integers(1, 8, n).astype(np.int32), rng.integers(1, 500, n).astype(np.int32)]
    w = rng.uniform(size=n) if weighted else None
    out = _core.crosstabs(a, Ga, bs, [7, 499], w, 2)
    for (p, j, x), b, Gb in zip(out, bs, [7, 499]):
        ref = pd.crosstab(a, b, values=w if weighted else np.ones(n), aggfunc="sum").reindex(
            index=range(1, Ga + 1), columns=range(1, Gb + 1)).fillna(0.0).to_numpy()
        dense = np.zeros((Ga, Gb))
        for g in range(Ga):
            cols = j[p[g]:p[g + 1]]
            assert np.all(np.diff(cols) > 0)
            dense[g, cols] = x[p[g]:p[g + 1]]
        assert np.allclose(dense, ref)


def test_lookup_nested_and_pair():
    rng = np.random.default_rng(3)
    vals = rng.normal(size=5)
    codes = np.array([1, 5, 0, 6, 3], dtype=np.int32)
    out = _core.group_lookup(vals, codes)
    assert np.array_equal(out[[0, 1, 4]], vals[[0, 4, 2]])
    assert np.isnan(out[[2, 3]]).all()
    assert _core.group_lookup(np.asfortranarray(np.column_stack([vals, vals])), codes).shape == (5, 2)
    a = np.repeat(np.arange(1, 3, dtype=np.int32), 6)
    b = np.repeat(np.arange(1, 7, dtype=np.int32), 2)
    assert _core.group_nested(a, b, 6) is True
    assert _core.group_nested(b, a, 2) is False
    n = 500
    a = rng.integers(1, 9, n).astype(np.int32)
    b = rng.integers(1, 6, n).astype(np.int32)
    codes, G, first, cnt = _core.group_code_pair(a, 8, b, 5)
    key = (a - 1) * 5 + b
    u = np.unique(key)
    assert G == len(u)
    assert np.array_equal(codes, np.searchsorted(u, key) + 1)
    assert np.array_equal(cnt, pd.Series(key).value_counts().sort_index().to_numpy())
    assert np.array_equal(first, [np.argmax(key == k) + 1 for k in u])


@pytest.mark.parametrize("x", [
    np.array([5, 3, 3, 9, 5], dtype=np.int32),
    np.array([5.0, 3.0, 3.0, 9.0, 5.0]),
    np.array([0.5, -0.0, 0.0, 1e300, 0.5]),
    np.array([1, 1000000000, -5, 7, 7], dtype=np.int64),
    np.array([True, False, True]),
])
def test_group_code(x):
    res = _core.group_code(x, 1000.0)
    codes, G, vals, cnt, hashed = res
    u, inv = np.unique(x, return_inverse=True)
    assert G == len(u)
    if not hashed:
        assert np.array_equal(codes, inv + 1)
        assert np.array_equal(vals, u)
    else:
        assert np.array_equal(vals[codes - 1], x)  # levels in order of first appearance
    assert np.array_equal(cnt, np.bincount(codes - 1))


def test_group_code_missing():
    assert _core.group_code(np.array([1.0, np.nan]), 1000.0) is None
