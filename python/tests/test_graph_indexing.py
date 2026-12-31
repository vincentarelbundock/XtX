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
    # Reuse the cached column in Python. The native call deduplicates
    # the three remaining entries and restores their request order.
    np.testing.assert_array_equal(seen, [[[1, 2, 2], [2, 1, 1]]])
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


def test_native_gram_pair_order_and_private_selectors():
    # Cross a radix byte boundary and interleave reversed duplicates.
    rng = np.random.default_rng(729)
    x = rng.normal(size=(19, 513))
    a = rng.integers(513, size=(2, 1024), dtype=np.int32)
    for pairs in (a, np.hstack([a, a[::-1]]), np.repeat(a[:, :1], 70, axis=1)):
        original = pairs.copy()
        pairs.flags.writeable = False
        got = _core.gram_pairs(x, pairs, 3)
        np.testing.assert_array_equal(pairs, original)
        np.testing.assert_allclose(got, (x.T @ x)[tuple(pairs)], atol=1e-12)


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


@pytest.mark.parametrize("transpose", [False, True])
def test_diagonal_and_pairs_share_one_structured_projection(monkeypatch, transpose):
    rng = np.random.default_rng(94)
    d = design_matrix("~ x * f + i", pd.DataFrame({
        "x": rng.normal(size=1303), "f": np.resize(list("abcde"), 1303), "i": np.arange(1303) % 4,
    }))
    X = np.asarray(d)
    ref = X.T @ X
    mask = np.arange(d.p) % 3 == 0
    key = ([3, 2, 2, 5, 2], [2, 3, 2, 1, 3])
    paired = _core.gram_pairs
    seen = []

    def record(*args):
        result = paired(*args)
        assert args[3:] == (True, True)
        seen.append(result[1])
        return result

    monkeypatch.setattr(_core, "gram_pairs", record)
    monkeypatch.setattr(_core, "gram_diag", lambda *args: pytest.fail("second moment pass"))
    with XtX.design_fuse() as f:
        g = d.T @ d
        diagonal = np.diagonal(g.T) if transpose else np.diag(g)
        outputs = [g[key], diagonal, g[mask, mask], g[2, 3], g.T[key], np.trace(g)]
        steps = dict(f._plan(f._state(outputs))[1])
        assert "diagonal" not in steps
        assert steps["selection"][-1] == diagonal.number
        got = f.compute(outputs)
    assert len(seen) == 1 and seen[0] is not None
    assert not got[1].flags.writeable
    for a, b in zip(got, [ref[key], ref.diagonal(), ref[mask, mask], ref[2, 3], ref.T[key], ref.trace()]):
        assert np.shape(a) == np.shape(b)
        np.testing.assert_allclose(a, b, atol=1e-10)
    got[0][:] = np.nan
    np.testing.assert_allclose(got[1], ref.diagonal(), atol=1e-10)


@pytest.mark.parametrize("kind", ["dense", "numeric", "mixed", "sparse"])
def test_combined_diagonal_selection_fallbacks(kind, monkeypatch):
    if kind == "sparse":
        monkeypatch.setattr(_core, "TABLE_CAP", 100)
    data = pd.DataFrame({
        "x": np.arange(400) % 11, "a": pd.Categorical(np.arange(400) % 20),
        "b": pd.Categorical(np.arange(400) // 20),
    })
    if kind == "dense":
        d = XtX.from_array(np.arange(1200.).reshape(400, 3))
    else:
        d = design_matrix("~ x" if kind == "numeric" else "~ x + a + b", data)
    if kind == "sparse":
        assert d._verdict() == 2
    X = np.asarray(d)
    expected = X.T @ X
    for key in [([], []), ([1, 0], [0, 1]), (slice(None), 1), (slice(None), np.arange(d.p))]:
        with XtX.design_fuse() as f:
            g = d.crossprod()
            diagonal, selected = f.compute([np.diag(g), g[key]])
        np.testing.assert_array_equal(diagonal, expected.diagonal())
        np.testing.assert_array_equal(selected, expected[key])
    with pytest.raises(IndexError):
        with XtX.design_fuse() as f:
            g = d.crossprod()
            f.compute([g[d.p, 0], np.diag(g)])


def test_combined_projection_discards_nonfinite_result(monkeypatch):
    d = design_matrix("~ x * a", pd.DataFrame({"x": np.arange(18.), "a": list("abc") * 6}))
    expected = d.crossprod()
    native = _core.gram_pairs
    attempts = []

    def decline(*args):
        selected, diagonal = native(*args)
        attempts.append(True)
        selected[:] = np.nan
        diagonal[0] = np.inf
        return selected, diagonal

    monkeypatch.setattr(_core, "gram_pairs", decline)
    with XtX.design_fuse() as f:
        g = d.T @ d
        entry, diagonal = f.compute([g[0, 0], np.diag(g)])
    assert attempts == [True]
    assert entry == expected[0, 0]
    np.testing.assert_array_equal(diagonal, expected.diagonal())
