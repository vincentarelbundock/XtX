"""Every local grouped sum and mean uses the checked transpose."""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal as same

import XtX
from _frames import design_matrix


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield
    finally:
        XtX.options(**old)


def check_selected(D, g, cols, sums):
    S = D[:, cols]
    same(g.T @ S, sums[:, cols])
    for stat in ("sum", "mean"):
        full = XtX.design_statistic(D, stat, by=g)
        narrow = XtX.design_statistic(S, stat, by=g)
        same(narrow.index, full.index)
        assert narrow.columns == [full.columns[j] for j in cols]
        same(narrow.values, full.values[:, cols])
        with np.errstate(invalid="ignore"):
            expected = sums if stat == "sum" else sums / g.counts[:, None]
        same(narrow.values, expected[:, cols])


@pytest.mark.parametrize("order", ["C", "F"])
def test_dense_selection_keeps_cancellation_and_stride(order):
    n = 65539
    A = np.zeros((n, 7), order=order)
    A[[0, 2048, 2049], 1] = [2.**60, 1., -2.**60]
    A[[0, 2048, 2049], 5] = [2.**60, -2.**60, 1.]
    A[3, 6] = np.inf
    A[2, 2] = np.nan
    D = XtX.Design(dense=A)
    g = XtX.design_groups(D, np.arange(n) % 4 == 3, levels={"key": [True, False]})
    ref = np.zeros((2, 7))
    ref[0, 6], ref[1, 2], ref[1, [1, 5]] = np.inf, np.nan, 1.
    for cols in ([6, 5, 1, 5], [1], [2, 0]):
        check_selected(D, g, cols, ref)


def test_raw_arrays_lists_and_empty_levels():
    A = np.array([[2.**60, 1.], [1., 0.], [-2.**60, 1.], [3., 4.]])
    g = XtX.design_groups(A, [1, 1, 1, 2], levels={"key": [2, 3, 1]})
    sums = [[3., 4.], [0., 0.], [1., 2.]]
    for v in (A[:, 0], A[:, 0].tolist()):
        same(g.T @ v, [3., 0., 1.])
        same(XtX.design_statistic(v, by=g).values, [[3.], [0.], [1.]])
    for x in (A.tolist(), A, np.asfortranarray(A), XtX.from_array(A)):
        same(g.T @ x, sums)
        same(XtX.design_statistic(x, by=g).values, sums)
        same(XtX.design_statistic(x, "mean", by=g).values, [[3., 4.], [np.nan, np.nan], [1/3, 2/3]])
        same(XtX.design_statistic(x), [4., 6.])
        same(XtX.design_statistic(x, "mean"), [1., 1.5])


def test_vector_values_do_not_become_row_labels():
    values = pd.Index([11., 20., 31.], name="prices")
    rows = pd.Index(["a", "b", "c"])
    g = XtX.design_groups(XtX.from_array(pd.DataFrame({"x": values}, index=rows)), [1, 2, 1])
    raw = XtX.design_statistic(values, by=g)
    assert raw.columns == ["prices"]
    same(raw.values[:, 0], g.T @ values)
    series = pd.Series(values, index=rows, name="amount")
    result = XtX.design_statistic(series, by=g)
    assert result.columns == ["amount"]
    same(result.values[:, 0], [42., 20.])
    with pytest.raises(ValueError, match="row index"):
        XtX.design_statistic(series.iloc[::-1], by=g)


def test_scaled_totals_check_each_borrowed_shape():
    a = np.ones((4, 3))
    d = XtX.Design(dense=a)
    scaled = (2 * d)[:, [1, 1]]
    combined = XtX.from_array(np.ones_like(a)) - d
    a.resize((3, 4))
    for view in (scaled, combined):
        with pytest.raises(ValueError, match="design dimensions"):
            view.mean()


def test_scaled_panels_keep_row_rounding_and_repeated_columns(monkeypatch):
    from XtX import _rows

    a = np.arange(1., 21.).reshape(4, 5)
    a[:, 3] = [2.**60, 1., -2.**60, 4.]
    a[3, 0] = 2.**-600
    d = XtX.Design(dense=a)
    f = XtX.from_blocks([dict(names=d.columns, codes=[3, 3, 3, 4])], n=4)
    g = XtX.design_groups(d, [1, 1, 1, 2])
    cols = [0, 3, 0]
    w = np.array([1., 1., 1., 2.**-600])
    scaled = d * w * (1 / w)  # The last entry of column zero rounds to zero.
    original = _rows.dense_core

    def bind(panel):
        assert panel.shape[1] <= 2
        return original(panel)

    monkeypatch.setattr(_rows._core, "block_rows", lambda *args: 2)
    monkeypatch.setattr(_rows, "dense_core", bind)
    same(g.T @ scaled[:, cols], [[18., 1., 18.], [0., 4., 0.]])
    outer = (scaled + d) * w * (1 / w)
    same(g.T @ outer[:, cols], [[36., 2., 36.], [0., 8., 0.]])
    # The indicator adds one to each of three entries, but only 1 + 1
    # changes the rounded entry. The two large entries still cancel.
    mixed = ((scaled + f) * .5)[:, cols]
    same(XtX.design_statistic(mixed, by=g).values, [[9., 1., 9.], [0., 2., 0.]])


def test_structured_selection_preserves_contrasts_and_repeats():
    i = np.arange(32771)
    data = pd.DataFrame(dict(f=pd.Categorical(i % 5), h=pd.Categorical(i % 3), x=(i % 9 - 4.) / 8))
    D = design_matrix("~ x * C(f, contr.sum) + x:C(h, contr.helmert)", data)
    g = XtX.design_groups(D, i % 4, levels={"key": [2, 4, 0, 1, 3]})
    ref = np.zeros((g.G, D.p))
    np.add.at(ref, g.codes - 1, np.asarray(D))  # all contributions are exact dyadics
    for cols in ([D.p - 1, 1, 0, 3, D.p - 1], [2], []):
        check_selected(D, g, cols, ref)


def test_selected_weights_and_scales_keep_checked_scores():
    D = XtX.from_blocks([
        dict(names=["x"], values=[[2.**60, 1., -2.**60, 4.]]),
        dict(names=["a"], codes=[0, 0, 0, 1], positions=[0]),
    ], n=4)
    g = XtX.design_groups(D, [1, 1, 1, 2])
    S = D[:, [1, 0, 0]]
    ref = np.array([[3., 1., 1.], [0., 4., 4.]])
    for x, w in ((S, np.ones(4)), (S * 1., None), (2 * S - S, None)):
        same(XtX.design_statistic(x, "sum", by=g, weights=w).values, ref)
        same(XtX.design_statistic(x, "mean", by=g, weights=w).values, ref / g.counts[:, None])
    scaled = S * np.array([1., 1., 1., np.inf])
    same(XtX.design_statistic(scaled, by=g).values[1], [np.nan, np.inf, np.inf])


@pytest.mark.parametrize("n,cols", [(3, []), (0, [2, 0]), (0, [])])
def test_empty_axes(n, cols):
    S = XtX.from_array(np.zeros((n, 3)))[:, cols]
    for stat in ("sum", "mean"):
        assert XtX.design_statistic(S, stat, by=np.arange(n)).shape == (n, len(cols))
