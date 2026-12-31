"""NumPy selection semantics on projected pure Grams."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core
from _frames import design_matrix


@pytest.mark.parametrize("structured", [False, True])
def test_project_advanced_gram_indices(structured):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(307, 11))
    if structured:
        d = design_matrix("~ x * f + i + b", pd.DataFrame({
            "x": x[:, 0], "f": np.resize(list("abcde"), len(x)),
            "i": np.arange(len(x)) % 5, "b": x[:, 1] > 0,
        }))
        x = np.asarray(d)
    else:
        d = XtX.from_array(x)
    mask = np.arange(d.p) % 3 == 0
    pairs = np.array([1, -1, 4, 1, 1])
    keys = [
        (pairs, [0, 2, 3, 0, 2]), (np.arange(d.p), np.arange(d.p)),
        (pairs.reshape(-1, 1), np.array([[2, 3, 4]])),
        np.ix_([3, 3, 0], [1, 3, 4]), (mask, mask),
        (2, mask), (slice(4, 1, -1), slice(1, 6, 2)), ([3, 2], slice(3)),
        (np.array([1, 1]), slice(None)), (slice(None), [0, 0, 2]),
        ([], []), (slice(None), []), np.int64(-1), (3, np.int32(-2)),
    ]
    with XtX.design_fuse() as f:
        g = d.T @ d
        z = [g[k] for k in keys]
        stages, steps = f._plan(f._state(z))
        assert stages[g.number] == -1
        assert [s for s, _ in steps].count("selection") == 1
        outputs = f.compute(z)
    expected = x.T @ x
    for k, y in zip(keys, outputs):
        ref = expected[k]
        assert type(y) is type(ref)
        assert np.shape(y) == np.shape(ref)
        np.testing.assert_allclose(y, ref, atol=1e-10)


def test_reuse_symmetric_pairs_and_columns(monkeypatch):
    x = np.random.default_rng(24).normal(size=(300, 12))
    d = XtX.from_array(x)
    paired = _core.gram_pairs
    seen = []

    def record(design, indices, threads):
        seen.append(indices.copy())
        return paired(design, indices, threads)

    monkeypatch.setattr(_core, "gram_pairs", record)
    with XtX.design_fuse() as f:
        g = d.T @ d
        a, b, c = f.compute([g[[1, 2, 3], [2, 1, 1]], g.T[[2, 3], [1, 0]], g[:, 3]])
    np.testing.assert_array_equal(seen, [[[1], [2]]])
    assert a[0] == a[1] == b[0]
    assert a[2] == c[1] and b[1] == c[0]


def test_select_mutable_index_at_execution():
    d = XtX.from_array(np.arange(24.).reshape(6, 4))
    indices = np.array([1, 2])
    expected = d.crossprod()
    with XtX.design_fuse() as f:
        g = d.T @ d
        selected = g[indices, indices]
        indices[:] = [2, 3]
        np.testing.assert_array_equal(f.compute(selected), expected[indices, indices])


@pytest.mark.parametrize("key", [
    ([1, 2], [1, 2, 3]), ([1, -7], [1, 0]), ([True, False], [1]), np.array([1., 3.]),
])
def test_invalid_gram_indices(key):
    d = XtX.from_array(np.arange(24.).reshape(6, 4))
    with pytest.raises(IndexError):
        with XtX.design_fuse() as f:
            f.compute((d.T @ d)[key])


@pytest.mark.parametrize("view", [lambda x: x, np.asfortranarray, lambda x: x[::-2, 1::-1], lambda x: x.T])
def test_dense_paired_indices_read_strides(view):
    x = view(np.arange(288.).reshape(48, 6))
    d = XtX.from_array(x)
    idx = ([0, -1, 1], [1, 0, 1])
    with XtX.design_fuse() as f:
        np.testing.assert_allclose(f.compute((d.T @ d)[idx]), (x.T @ x)[idx])


def test_native_gram_pair_validation():
    x = np.eye(3)
    with pytest.raises(IndexError):
        _core.gram_pairs(x, np.array([[0], [3]], dtype=np.int32), 1)
    with pytest.raises(ValueError):
        _core.gram_pairs(x, np.array([[0, 1]], dtype=np.int32), 1)
    with pytest.raises(ValueError):
        _core.gram_pairs(x.astype(np.float32), np.array([[1], [0]], dtype=np.int32), 1)
    assert _core.gram_pairs(x, np.empty((2, 0), dtype=np.int32), 1).shape == (0,)


def test_full_matrix_and_array_selections_are_independent():
    d = XtX.from_array(np.arange(80.).reshape(20, 4))
    with XtX.design_fuse() as f:
        g = d.T @ d
        full, a, b = f.compute([g, g[[1, 2], [0, 2]], d.crossprod()[[1, 2], [0, 2]]])
        np.testing.assert_array_equal(a, full[[1, 2], [0, 2]])
        assert not np.shares_memory(full, a) and not np.shares_memory(a, b)
        a[0] = np.nan
        assert full[1, 0] == b[0]


def test_sparse_pairs_without_joint_moment_tables(monkeypatch):
    # The two single-factor tables fit but their joint table does not.
    monkeypatch.setattr(_core, "TABLE_CAP", 100)
    d = design_matrix("~0 + a + b", pd.DataFrame({
        "a": pd.Categorical(np.arange(400) % 20),
        "b": pd.Categorical(np.arange(400) // 20),
    }))
    assert d._verdict() == 2
    x = np.asarray(d)
    seen = []
    paired = _core.gram_pairs

    def record(design, indices, threads, moments):
        seen.append(moments)
        return paired(design, indices, threads, moments)

    monkeypatch.setattr(_core, "gram_pairs", record)
    key = ([0, 2, 27, 1], [1, 2, 3, 0])
    with XtX.design_fuse() as f:
        g = d.T @ d
        z = g[key]
        got = f.compute(z)
    assert seen == [False]
    np.testing.assert_array_equal(got, (x.T @ x)[key])
