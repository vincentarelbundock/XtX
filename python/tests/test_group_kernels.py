"""The grouping kernels of the C core (core/groups.c) against NumPy and pandas."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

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


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("width", [2, 7])
def test_group_sum_column_partitions(order, width):
    # Unequal column slices must keep the full row stride. Each column
    # visits rows in serial order across multiple partial sums.
    rng = np.random.default_rng(42)
    codes = rng.integers(1, 18, 40003, dtype=np.int32)
    w = np.array(rng.normal(size=(codes.size, width)), order=order)
    expected = np.column_stack([
        _core.group_sum(codes, 17, col.copy(), 1) for col in w.T
    ])
    np.testing.assert_array_equal(_core.group_sum(codes, 17, w, 4), expected)


@pytest.mark.parametrize("groups", [65535, 65536, 65537])
def test_group_sum_chunk_order(groups):
    # Four equal chunks of one column. Cancellation distinguishes a left
    # fold from pairwise addition, including in the last partial slice.
    codes = np.tile(np.arange(1, groups + 1, dtype=np.int32), 16)
    w = np.repeat([2.0**56, 1., -(2.0**56), 1.], 4 * groups)
    result = _core.group_sum(codes, groups, w, 4)
    np.testing.assert_array_equal(result, np.full(groups, 4.))


@pytest.mark.parametrize("width", [1, 32, 33])
def test_crosstab_skewed_buckets(width):
    # One long bucket, one short bucket and empty buckets. Descending
    # codes exercise odd and even heap sizes.
    a = np.ones(32769, dtype=np.int32)
    a[-1] = 4
    b = (width - np.arange(a.size, dtype=np.int32) % width)
    weights = np.arange(a.size, dtype=float) % 7
    p, j, x = _core.crosstab(a, 4, b, width, weights, 4)
    np.testing.assert_array_equal(p, [0, width, width, width, width + 1])
    np.testing.assert_array_equal(j, np.r_[np.arange(width), b[-1] - 1])
    np.testing.assert_array_equal(x[:-1], np.bincount(b[:-1] - 1, weights[:-1]))
    assert x[-1] == weights[-1]


@pytest.mark.parametrize("weighted", [False, True])
def test_crosstab(weighted):
    rng = np.random.default_rng(2)
    n, Ga = 2000, 30
    a = rng.integers(1, Ga + 1, n).astype(np.int32)
    bs = [rng.integers(1, 8, n).astype(np.int32), rng.integers(1, 500, n).astype(np.int32)]
    w = rng.uniform(size=n) if weighted else None
    for b, Gb in zip(bs, [7, 499]):
        p, j, x = _core.crosstab(a, Ga, b, Gb, w, 2)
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
    codes, G, levels, cnt = _core.key_groups([a, b])
    key = (a - 1) * 5 + b
    u = np.unique(key)
    assert G == len(u)
    assert np.array_equal(codes, np.searchsorted(u, key) + 1)
    assert np.array_equal(cnt, pd.Series(key).value_counts().sort_index().to_numpy())
    assert np.array_equal(levels, [(u - 1) // 5 + 1, (u - 1) % 5 + 1])


@pytest.mark.parametrize("x", [
    np.array([5, 3, 3, 9, 5], dtype=np.int32),
    np.array([5.0, 3.0, 3.0, 9.0, 5.0]),
    np.array([0.5, -0.0, 0.0, 1e300, 0.5]),
    np.array([1, 1000000000, -5, 7, 7], dtype=np.int64),
    np.array([True, False, True]),
])
def test_key_groups(x):
    codes, G, (levels,), counts = _core.key_groups([x])
    u, inverse = np.unique(x, return_inverse=True)
    assert G == len(u) and np.array_equal(levels, u) and np.array_equal(codes, inverse + 1)
    assert np.array_equal(counts, np.bincount(inverse))


def test_key_groups_missing():
    assert _core.key_groups([np.arange(2), np.array([1.0, np.nan])]) == 2


@pytest.mark.parametrize("last", [16, 17, 1_000_000])
def test_sparse_factor_key_order(last):
    # The inclusive span crosses four times the row count.
    a = np.array([last, 1, 4, last], dtype=np.int32)
    for key in (a, (a, last)):
        codes, size, (levels,), counts = _core.key_groups([key])
        assert size == 3
        np.testing.assert_array_equal(levels, [1, 4, last])
        np.testing.assert_array_equal(codes, [3, 1, 2, 3])
        np.testing.assert_array_equal(counts, [1, 1, 2])


def test_mixed_structured_sums_and_gram():
    """Simple and compound factor terms together, including a partial final block."""
    import XtX

    rng = np.random.default_rng(19)
    n = 4101
    data = pd.DataFrame(dict(f=pd.Categorical(rng.integers(4, size=n)),
                             h=pd.Categorical(rng.integers(3, size=n)),
                             x=rng.normal(size=n), z=rng.normal(size=n)))
    d = design_matrix("x * f + f:h + z + z:h + x:z", data)
    x = np.asarray(d)
    g = np.arange(n) % 7
    for weights in (None, rng.normal(size=n)):
        wx = x if weights is None else weights[:, None] * x
        scores = XtX.design_statistic(d, "sum", by=g, weights=weights)
        np.testing.assert_allclose(scores, np.stack([wx[g == i].sum(0) for i in range(7)]), atol=1e-10)
        np.testing.assert_allclose(d.crossprod() if weights is None else d.T @ (weights[:, None] * d), x.T @ wx, atol=1e-10)
