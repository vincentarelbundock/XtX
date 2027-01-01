"""Group presentation, cached counts and row order across local consumers."""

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


def test_categorical_vector_ranks_observed_levels_only(monkeypatch):
    pd = pytest.importorskip("pandas")
    X = np.arange(12.).reshape(6, 2)
    key = pd.Categorical(["z", "b", "a", "a", "a", "z"], categories=["z", "unused", "b", "a"])
    groups = XtX.design_groups(X, key)
    np.testing.assert_array_equal(groups.counts, [2, 1, 3])

    def unexpected(*args, **kwargs):
        pytest.fail("expanded row labels or recomputed available counts")

    with monkeypatch.context() as guard:
        guard.setattr(_groups._Coded, "values", unexpected)
        guard.setattr(np, "bincount", unexpected)
        bare = XtX.design_statistic(X, "mean", by=key)
        explicit = XtX.design_statistic(X, "mean", by=groups)
        sizes = XtX.design_statistic(X, "nobs", by=key)
    assert list(bare.index) == ["a", "b", "z"]
    assert list(explicit.index) == ["z", "b", "a"]
    np.testing.assert_array_equal(bare.values, [[6., 7.], [2., 3.], [5., 6.]])
    np.testing.assert_array_equal(bare.values, explicit.values[::-1])
    np.testing.assert_array_equal(sizes.values, [[3, 3], [1, 1], [2, 2]])
    with pytest.raises(ValueError, match="missing"):
        XtX.design_statistic(X, "sum", by=pd.Categorical(["a"] * 5 + [None]))


def test_weighted_means_keep_the_partition_for_both_totals():
    X = np.tile([[2., 3.], [4., -2.]], (4, 1))
    key = np.tile([2, 1], 4)
    w = np.repeat([2.**54, 1., -2.**54, 1.], 2)
    g = XtX.design_groups(X, key, levels={"key": [2, 3, 1]})
    expected = np.array([[2., 3.], [np.nan, np.nan], [4., -2.]])
    for by in (g, pickle.loads(pickle.dumps(g))):
        mean = XtX.design_statistic(X, "mean", by=by, weights=w)
        np.testing.assert_array_equal(mean.values, expected)
        np.testing.assert_array_equal(by @ mean, X)
    np.testing.assert_array_equal(XtX.design_statistic(X, "mean", by=key, weights=w).values, expected[[2, 0]])


def test_grouping_column_subsets_and_combinations_retains_all_orders():
    X = XtX.from_array(np.arange(8.).reshape(4, 2), names=["a", "b"])
    Y = XtX.from_array(np.arange(8., 16.).reshape(4, 2), names=["a", "b"])
    selected = X[[3, 2, 0]]
    g = XtX.design_groups(selected[:, [0]], [1, 2, 1])
    np.testing.assert_array_equal(g.T @ selected[:, [1]], [[8.], [5.]])
    together = XtX.design_groups(selected - Y[[3, 2, 0]], [1, 2, 1])
    for other in (X, Y):
        with pytest.raises(ValueError, match="row"):
            together.T @ other[[0, 2, 3]]
    with pytest.raises(ValueError, match="row"):
        XtX.design_groups(selected - X[[0, 2, 3]], [1, 2, 1])


def test_checked_raw_sums_agree_with_a_wrapped_matrix():
    n = 65539
    X = np.zeros((n, 2))
    X[[0, 2048, 2049]] = [[1e16, 3.], [-1e16, 4.], [1., 5.]]
    g = XtX.design_groups(X, np.ones(n, dtype=np.int32))
    expected = np.array([[1., 12.]])
    np.testing.assert_array_equal(g.T @ X, expected)
    np.testing.assert_array_equal(g.T @ X[:, 0], expected[:, 0])
    np.testing.assert_array_equal(g.T @ XtX.from_array(X), expected)


def test_raw_indicator_products_use_checked_integer_sums_across_layouts(monkeypatch):
    from XtX import _core, _plan

    # Each large pair surrounds a small integer that a left fold can lose.
    large = 2**54
    x = np.array([[large, 5, -large, 1, 2], [1, 2, 1, 2, 3], [-large, 7, large, 3, 4],
                  [-large, 1, large, 4, 5], [1, 0, -1, 5, 6], [large, 2, -large, 6, 7]], dtype=float)
    key = np.repeat([2, 1], 3)
    levels = [1, 3, 2]
    groups = XtX.design_groups(x, key, levels={"key": levels})
    panels = []
    original = _plan.primitive_matrices

    def track(matrices, *args, **kwargs):
        panels.append(matrices[0])
        return original(matrices, *args, **kwargs)

    # Exercise multiple strips without allocating a large test matrix.
    monkeypatch.setattr(_core, "block_rows", lambda _: 2)
    monkeypatch.setattr(_plan, "primitive_matrices", track)
    for y in (x, np.asfortranarray(x), x[:, ::-1], np.asfortranarray(x, dtype=np.int64)):
        expected = np.array([[sum(map(int, col)) for col in y[key == k].T] for k in levels])
        panels.clear()
        np.testing.assert_array_equal(groups.T @ y, expected)
        if y.flags.f_contiguous and y.dtype == np.float64:
            assert len(panels) == 1 and np.shares_memory(panels[0], y)
        else:
            assert max(panel.shape[1] for panel in panels) <= 2
        np.testing.assert_array_equal(groups.T @ y[:, 0], expected[:, 0])
    assert (groups.T @ x[:, :0]).shape == (len(levels), 0)


def _score(X, u):
    return dict(s=X.T @ u)


def test_positional_inputs_leave_the_last_owned_alignment_intact(monkeypatch):
    raw = np.arange(8.).reshape(4, 2)
    X = XtX.from_array(raw)[[3, 0, 2, 1]]
    owned = XtX.design_own(X)
    groups = XtX.design_groups(X, [1, 2, 1, 2])
    plan = XtX.design_compile(_score, coefficients=None, rows="u")
    first = plan.bind(owned, by=groups)
    # Neither a positional sum nor another binding with no labels or
    # selection can add information about the last known row order.
    np.testing.assert_array_equal(groups.T @ raw, [[4., 6.], [8., 10.]])
    plan.bind(XtX.design_own(raw), by=groups)
    with pytest.raises(ValueError, match="row"):
        groups.T @ raw[:-1]

    def unexpected(*args, **kwargs):
        pytest.fail("rescanned previously aligned owned inputs")

    with monkeypatch.context() as guard:
        guard.setattr(_groups, "_check_order", unexpected)
        again = plan.bind(owned, by=groups)
    u = np.ones(4)
    np.testing.assert_array_equal(again(u=u)["s"], first(u=u)["s"])
    with pytest.raises(ValueError, match="row"):
        plan.bind(XtX.design_own(X[::-1]), by=groups)


def test_weighted_groups_respect_labels_of_either_operand(monkeypatch):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"w": [2., 3., 5.]}, index=list("abc"))
    left = XtX.design_groups(frame, [1, 1, 2])
    positional = XtX.design_groups(frame.to_numpy(), [1, 2, 1])
    w = frame["w"]
    reversed_weights = w.iloc[::-1]

    def unexpected(*args, **kwargs):
        pytest.fail("converted a misaligned weight column")

    with monkeypatch.context() as guard:
        guard.setattr(pd.Series, "to_numpy", unexpected)
        with pytest.raises(ValueError, match="row indexes"):
            left.__rmul__(reversed_weights)
    with pytest.raises(ValueError, match="row indexes"):
        left.T @ (reversed_weights * positional)
    np.testing.assert_array_equal((left.T @ (w * positional)).toarray(), [[2., 3.], [5., 0.]])
    np.testing.assert_array_equal((positional.T @ (w * left)).toarray(), [[2., 5.], [3., 0.]])


def test_frequency_weights_keep_index_without_grouping():
    pd = pytest.importorskip("pandas")
    x = pd.Series([2., 3., 5.], index=list("abc"))
    w = pd.Series([1., 2., 3.], index=x.index)
    for stat in ("var", "sd"):
        with pytest.raises(ValueError, match="row indexes"):
            XtX.design_statistic(x, stat, weights=w.iloc[::-1])
        ref = np.repeat(x.to_numpy(), w.to_numpy(dtype=int))
        result = XtX.design_statistic(x, stat, weights=w)
        np.testing.assert_allclose(result, [ref.var(ddof=1) if stat == "var" else ref.std(ddof=1)])


def test_generated_offsets_are_positional_but_replacement_labels_are_checked():
    pd = pytest.importorskip("pandas")
    X = XtX.from_blocks([dict(names=["a"], values=[np.arange(3.)])], n=3)
    keys = pd.Series([1, 2, 1], index=list("abc"))
    g = XtX.design_groups(X, keys)
    np.testing.assert_array_equal(g.T @ X, [[2.], [1.]])
    X.index = np.array(list("cba"))
    with pytest.raises(ValueError, match="row indexes"):
        g.T @ X


@pytest.mark.parametrize("threads", [1, 4])
def test_indicator_product_keeps_small_terms_on_borrowed_and_mapped_designs(threads):
    XtX.options(threads=threads)
    large = 2.**60
    raw = np.asfortranarray([[large, 1.], [1., 1.], [-large, 1.], [5., 0.]])
    g = XtX.design_groups(raw, [1, 1, 1, 2], levels={"key": [2, 3, 1]})
    dense = XtX.from_array(raw)
    mapped = XtX.from_blocks([dict(names=["x"], values=[raw[:, 0]]),
                              dict(names=["a"], codes=[0, 0, 0, 1], positions=[0])], n=4)
    cols = [1, 0, 0]
    for unit in (1., 3.):
        raw[1, 0] = unit
        expected = np.array([[5., 0.], [0., 0.], [unit, 3.]])
        np.testing.assert_array_equal(g.T @ raw[:, 0], expected[:, 0])
        for x in (raw, dense, mapped):
            np.testing.assert_array_equal(g.T @ x, expected)
            np.testing.assert_array_equal(g.T @ x[:, cols], expected[:, cols])
            np.testing.assert_array_equal(XtX.design_statistic(x, "sum", by=g).values, expected)
            np.testing.assert_array_equal(XtX.design_statistic(x[:, cols], by=g).values, expected[:, cols])

    raw[3, 0] = np.inf
    expected[0, 0] = np.inf
    for x in (dense, mapped):
        np.testing.assert_array_equal(g.T @ x, expected)
        np.testing.assert_array_equal(g.T @ x[:, cols], expected[:, cols])


def test_indicator_product_checked_fallback_with_scaled_implicit_zero(monkeypatch):
    from XtX import _plan

    d = XtX.from_blocks([dict(names=["x"], values=[[2.**60, 1., -2.**60, 2.]]),
                         dict(names=["a"], codes=[0, 0, 0, 1], positions=[0])], n=4)
    g = XtX.design_groups(d, [1, 1, 1, 2])
    monkeypatch.setattr(_plan, "primitive", lambda *args, **kwargs: None)
    np.testing.assert_array_equal(g.T @ d, [[1., 3.], [2., 0.]])
    scaled = d * np.array([1., 1., 1., np.inf])
    np.testing.assert_array_equal(g.T @ scaled, [[1., 3.], [np.inf, np.nan]])


def test_selected_transposes_pass_only_requested_columns(monkeypatch):
    from XtX import _core

    x = np.asfortranarray([[np.nan, 2.**60, 4., 1.], [np.inf, 1., 5., 1.],
                           [-np.inf, -2.**60, 6., 1.], [0., 3., 7., 0.]])
    d = XtX.from_array(x)
    cols = [3, 1, 1]
    g = XtX.design_groups(d, [1, 1, 1, 2], levels={"key": [2, 3, 1]})
    u = np.array([1., 1., 1., -1.])
    calls = []
    rows = _core.rows

    def narrow(op, spec, *args):
        assert op == 1
        np.testing.assert_array_equal(spec[4], cols)
        out = rows(op, spec, *args)
        assert out.shape[0] == len(cols)
        calls.append((out.shape[1], args[0] is None))
        return out

    with monkeypatch.context() as guard:
        guard.setattr(_core, "rows", narrow)
        selected = d[:, cols]
        np.testing.assert_array_equal(selected.T @ u, [3., -2., -2.])
        np.testing.assert_array_equal(selected.T @ np.column_stack((u, -u)), [[3., -3.], [-2., 2.], [-2., 2.]])
        np.testing.assert_array_equal(g.T @ selected, [[0., 3., 3.], [0., 0., 0.], [3., 1., 1.]])
        expected = [[0., -3., -3.], [0., 0., 0.], [3., 1., 1.]]
        np.testing.assert_array_equal(XtX.design_statistic(selected, "sum", by=g, weights=u).values, expected)
        np.testing.assert_array_equal(g.T @ (selected * u), expected)
        np.testing.assert_array_equal(XtX.design_statistic(selected, "sum", by=g).values[2], [3., 1., 1.])
    # Unit sums pass no fabricated vector of ones.
    assert calls == [(1, False), (2, False), (3, True), (3, False), (3, True), (3, True)]
    assert (g.T @ d[:, []]).shape == (3, 0)
    assert (d[:, []].T @ u).shape == (0,)


def test_selected_scores_round_scales_before_the_response():
    d = XtX.from_array(np.array([[2., 0., np.nan]]))
    scaled = (d * np.finfo(float).max)[:, [1, 0, 1]]
    g = XtX.design_groups(d, [1])
    # Moving the row scale onto the quarter would avoid the original overflow.
    np.testing.assert_array_equal(scaled.T @ np.array([.25]), [0., np.inf, 0.])
    np.testing.assert_array_equal(XtX.design_statistic(scaled, "sum", by=g, weights=[.25]).values,
                                  [[0., np.inf, 0.]])
