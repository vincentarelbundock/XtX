import numpy as np
import pytest

import XtX
from _graph_checks import assert_float_behavior


@pytest.mark.parametrize("row", [False, True])
def test_gram_selection(row):
    x = np.random.default_rng(8).normal(size=(51, 6))
    d = XtX.from_array(x)
    expected = x.T @ x
    with XtX.design_fuse() as f:
        g = d.T @ d
        axis = g[-1] if row else g[:, -1]
        outputs = [axis, g[2, -1], g[-1, 2], np.diag(g)]
        stages, steps = f._plan(f._state(outputs))
        assert stages[g.number] == -1
        assert [s for s, _ in steps].count("selection") == 1
        got = f.compute(outputs)
        for a, b in zip(got, [expected[-1] if row else expected[:, -1],
                              expected[2, -1], expected[-1, 2], expected.diagonal()]):
            np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(f.compute(g), expected)


def test_selection_fallback():
    x = np.arange(20.).reshape(5, 4)
    d = XtX.from_array(x)
    with XtX.design_fuse() as f:
        g = d.crossprod()
        a, b = f.compute([g[0], g[:, 1]])
        a[1] = 123
        assert b[0] == (x.T @ x)[0, 1]  # collect isolates returned arrays
    with XtX.design_fuse() as f:
        g = d.T @ d
        full, view, boolean = f.compute([g, g[:, 0], g[True]])
        np.testing.assert_array_equal(boolean, full[True])
        assert not np.shares_memory(full, view)
    with XtX.design_fuse() as f:
        g = d.crossprod(weights=np.arange(5.))
        np.testing.assert_allclose(f.compute(g[1]), (x.T @ (np.arange(5.)[:, None]*x))[1])
    with pytest.raises(IndexError):
        with XtX.design_fuse() as f:
            f.compute((d.T @ d)[4, 0])


def test_selection_preserves_overflow_in_unrequested_column():
    d = XtX.from_array(np.array([[1., 1e300], [2., 0.]]))

    def fused():
        with XtX.design_fuse() as f:
            return f.compute((d.T @ d)[0, 0])

    with np.errstate(over="raise"):
        assert_float_behavior(lambda: (d.T @ d)[0, 0], fused)


def test_separate_symmetric_readers_share_one_selection():
    x = np.random.default_rng(684).normal(size=(61, 7))
    d = XtX.from_array(x)
    gram = x.T @ x
    with XtX.design_fuse() as f:
        g, h = d.T @ d, d.crossprod()
        z = [g.T[:, 2], h[2, 1], h[1, 2], g[2, :], np.trace(g.T)]
        stages, steps = f._plan(f._state(z))
        assert stages[g.number] == stages[h.number] == -1
        assert [s for s, _ in steps].count("selection") == 1
        for a, b in zip(f.compute(z), [gram[:, 2], gram[2, 1], gram[1, 2], gram[2], gram.trace()]):
            np.testing.assert_allclose(a, b)


def test_matrix_action_keeps_rounded_gram():
    x = np.array([[1.e8, 1.e8+1]])
    d = XtX.from_array(x)
    b = np.array([1., -1.])
    with XtX.design_fuse() as f:
        g = d.T @ d
        z = [g @ b, g[1, 0], np.diag(g), np.sum(g)]
        assert f._plan(f._state(z))[0][g.number] >= 0
        np.testing.assert_array_equal(f.compute(z)[0], (x.T @ x) @ b)


def test_separately_written_full_gram_supplies_indices():
    x = np.random.default_rng(22).normal(size=(17, 4))
    d = XtX.from_array(x)
    with XtX.design_fuse() as f:
        z = [(d.T @ d)[:, 2], d.crossprod(), d.crossprod()[2, 0]]
        _, steps = f._plan(f._state(z))
        assert "selection" not in dict(steps)
        col, full, cell = f.compute(z)
        np.testing.assert_array_equal(col, full[:, 2])
        assert cell == full[2, 0]
        assert not np.shares_memory(col, full)


@pytest.mark.parametrize("key", [
    (slice(1, None), slice(1, None)),
    np.ix_(np.arange(19, 0, -1), np.arange(1, 20)),
    (slice(None), np.arange(10)),
])
def test_large_projection_uses_full_gram(monkeypatch, key):
    from XtX import _core, _algebra

    D = XtX.from_array(np.random.default_rng(4).normal(size=(137, 20)))
    expected = (D.T @ D)[key]

    def no_projection(*args, **kwargs):
        pytest.fail("the full symmetric product does less work")

    monkeypatch.setattr(_core, "gram_pairs", no_projection)
    monkeypatch.setattr(_algebra, "_gram_sel", no_projection)
    with XtX.design_fuse() as f:
        np.testing.assert_array_equal(f.compute((D.T @ D)[key]), expected)


def test_rectangle_counts_distinct_axes_and_preserves_repetition():
    x = np.random.default_rng(13).normal(size=(71, 12))
    d = XtX.from_array(x)
    i = np.tile([-1, 3, 3], 20)
    j = np.tile([5, 4], 25)
    key = np.ix_(i, j)
    with XtX.design_fuse() as f:
        g = d.T @ d
        z = g[key]
        # The compact rectangle needs four products, even though the
        # expanded result contains more elements than the full Gram.
        result = f.compute(z)
        np.testing.assert_allclose(result, (x.T @ x)[key])
