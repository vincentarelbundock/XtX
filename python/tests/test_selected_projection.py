"""Checked predictions for full designs and selected columns."""

import numpy as np
from numpy.testing import assert_array_equal as same
import pytest

import XtX
from _sums import assert_rows


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("kind", ["dense", "borrowed", "formula", "indicators"])
def test_checked_predictions_with_one_and_many_responses(kind, threads):
    XtX.options(threads=threads)
    A = np.ones((17, 3))
    if kind == "formula":
        pd = pytest.importorskip("pandas")
        model_matrix = pytest.importorskip("formulaic").model_matrix
        X = model_matrix("~ a + b", pd.DataFrame(A[:, 1:], columns=["a", "b"]),
                         materializer=XtX.FormulaicMaterializer)
    elif kind == "indicators":
        codes = np.zeros(len(A), dtype=np.int32)
        X = XtX.from_blocks([dict(names=[j], codes=codes) for j in "abc"], n=len(A))
    else:
        X = XtX.from_array(A) if kind == "dense" else XtX.Design(dense=A)
    b = np.array([2.**60, 1., -2.**60])
    for B in (b, b[:, None], np.column_stack((b, -b))):
        assert_rows(X @ B, A, B)


def test_nonfinite_coefficients_observe_implicit_zeros():
    codes = np.array([0, 1, 2, 0])
    A = np.eye(3)[codes]
    X = XtX.from_blocks([dict(names=list("abc"), codes=codes)], n=len(A))
    B = np.array([[np.inf, 1., 0.], [1., 2., np.nan], [1., 3., 1.]])
    with np.errstate(invalid="ignore"):
        expected = np.sum(A[:, :, None] * B[None, :, :], axis=1)
        for D in (X, XtX.from_array(A)):
            same(D @ B[:, 0], expected[:, 0])
            same(D @ B, expected)


def test_scale_rounds_entries_before_prediction_and_quadratic_form():
    # Scaling the dot product instead would give -0.75.
    A = 1.5 + np.array([[2., 3.]]) * 2.**-52
    X = .75 * XtX.from_array(A)
    b = np.array([1., -1.]) * 2.**52
    same(X @ b, [0.])
    same(X @ np.column_stack((b, -b)), [[0., 0.]])
    same(XtX.quadratic_diagonal(X, np.column_stack((b, np.zeros(2)))), [0.])


def test_borrowed_rows_are_converted_by_panel(monkeypatch):
    from XtX import _core, _rows

    A = np.arange(21.).reshape(7, 3)
    codes = np.arange(len(A)) % 3
    s = np.arange(len(A), dtype=float)
    X = XtX.Design(dense=A, names=list("abc"))
    Y = XtX.from_blocks([dict(names=list("abc"), codes=codes)], n=len(A))
    cols = [2, 0, 2]
    B = np.arange(6.).reshape(3, 2)
    D = ((s * X + Y) * (s - 1))[:, cols]
    expected = ((s[:, None] * A + np.eye(3)[codes]) * (s - 1)[:, None])[:, cols] @ B
    dense_core = _rows.dense_core

    def bounded(a):
        assert not a.size or len(a) <= 2
        return dense_core(a)

    monkeypatch.setattr(_core, "block_rows", lambda p: 2)
    monkeypatch.setattr(_rows, "dense_core", bounded)
    same(D @ B[:, 0], expected[:, 0])
    same(D @ B, expected)
    same(X[:, []] @ np.empty(0), np.zeros(len(A)))


@pytest.mark.parametrize("cols,b", [
    ([1, 1, 1], [2.**60, 1., -2.**60]),
    ([1, 0, 1, 0, 1], [2.**60, 2., 1., -2., -2.**60]),
])
def test_repeated_coefficients_preserve_cancellation(cols, b):
    # In exact arithmetic all but one copy of column 1 cancel.
    # Adding coefficients in binary64 before prediction loses the unit.
    A = np.array([[2., -3.], [4., 1.], [5., 0.]])
    X = XtX.from_array(A)[:, cols]
    b = np.array(b)
    same(X @ b, A[:, 1])
    same(X @ np.column_stack((b, -b)), np.column_stack((A[:, 1], -A[:, 1])))


def test_omitted_nonfinite_values_and_strided_coefficients():
    A = np.array([[1., np.nan, 3.], [-2., np.inf, 0.], [4., -np.inf, -1.]], order="F")
    cols = [2, 0, 2]
    X = XtX.from_array(A)[:, cols]
    B = np.arange(18.).reshape(3, 6)[::-1, ::2]
    same(X @ B, A[:, cols] @ B)
    same(X @ B[:, :1], A[:, cols] @ B[:, :1])


def test_selected_implicit_zeros_nonfinite_scales_and_coefficients():
    codes = np.array([0, 1, 2, 0, 1, 2])
    D = XtX.from_blocks([dict(names=list("abc"), codes=codes)], n=len(codes))
    cols = [2, 0, 2]
    scales = np.array([1., -1., 2., np.inf, np.nan, -np.inf])
    B = np.array([[2., np.inf, 0.], [1., 0., np.nan], [3., 1., 1.]])
    with np.errstate(invalid="ignore"):
        A = np.eye(3)[codes][:, cols] * scales[:, None]
        expected = np.sum(A[:, :, None] * B[None, :, :], axis=1)
        for X in (D, 2 * D - D):
            S = scales * X[:, cols]
            same(S @ B, expected)
            same(S @ B[:, 0], expected[:, 0])


@pytest.mark.parametrize("n,cols", [(3, []), (0, [2, 0]), (3, [1, 1])])
def test_selected_prediction_shapes(n, cols):
    S = XtX.from_array(np.zeros((n, 3)))[:, cols]
    k = len(cols)
    same(S @ np.ones(k), np.zeros(n))
    for width in (0, 1, 3):
        same(S @ np.ones((k, width)), np.zeros((n, width)))
    with pytest.raises(ValueError, match="columns"):
        S @ np.ones(3)


def test_exceptional_projection_follows_selected_order():
    # Two large finite terms overflow together before meeting infinity.
    # A scale forces the general reader, which lists rows in parent order.
    M = np.finfo(float).max
    X = XtX.from_array(np.array([[-M, np.inf, -M], [-1., 2., 5.]]))
    for D in (X, np.ones(2) * X):
        same(D[:, [0, 2, 1]] @ np.ones(3), np.array([np.nan, 6.]))


@pytest.mark.parametrize("threads", [1, 4])
def test_mixed_range_projection_including_final_rows(threads):
    XtX.options(threads=threads)
    # The first and penultimate rows cancel opposite overflowing products.
    # The last row has a true overflow. Two half-quanta can be lost.
    n, q, m = 8195, 2.**-1074, np.finfo(float).max
    A = np.zeros((n, 5), order="F")
    A[:, 2] = 1.
    A[[0, -2]] = [2., 2., 0., .5, .5]
    A[-1] = [2., 0., 0., .5, .5]
    B = np.array([[1., 1., 1., 0., 0.], [m, -m, 1., 2., 0.], [0., 0., 1., q, q]]).T
    want = np.ones((n, 3))
    want[[0, -2]] = [4., 1., 0.]
    want[-1] = [2., np.inf, 0.]
    got = XtX.from_array(A) @ B
    tiny = [0, -2, -1]
    assert_rows(got[tiny], A[tiny], B)
    got[tiny, 2] = 0.
    same(got, want)


@pytest.mark.parametrize("threads", [1, 4])
def test_late_nonfinite_response_preserves_other_scores(threads):
    XtX.options(threads=threads)
    # Infinity meets an implicit zero. Finite responses on both sides
    # must retain their own cancellation residuals.
    codes = np.repeat([0, 1], 3)
    X = XtX.from_blocks([dict(names=["a", "b"], codes=codes)], n=len(codes))
    j = np.arange(1., 132.)
    Y = np.empty((6, len(j)), order="F")
    Y[[0, 5]] = 2.**100
    Y[[2, 3]] = -2.**100
    Y[1], Y[4] = j, -j
    Y[0, 129] = np.inf
    want = np.stack((j, -j))
    want[:, 129] = [np.inf, np.nan]
    with np.errstate(invalid="ignore"):
        same(X.T @ Y, want)
