"""Quadratic diagonals stay within their bound across layouts and selections."""

import numpy as np
from numpy.testing import assert_array_equal
import pytest

import XtX
from _sums import assert_quadratic


@pytest.fixture(autouse=True)
def threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def check_cancellation(x, n):
    # The two powers cancel exactly, and any sum in binary64 can lose the middle term.
    terms = [2.**200, 1., -2.**200]
    inner = np.zeros((3, 3))
    inner[:, 0] = terms
    for V in (inner, np.diag(terms)):
        assert_quadratic(XtX.quadratic_diagonal(x, V), np.ones((n, 3)), V)


@pytest.mark.parametrize("n", [1, 7])
@pytest.mark.parametrize("layout", ["C", "F", "dense", "blocks"])
def test_numeric_quadratic_cancellation(n, layout):
    if layout == "dense":
        x = XtX.from_array(np.ones((n, 3)))
    elif layout == "blocks":
        x = XtX.from_blocks([dict(names=[key], values=[np.ones(n)]) for key in "abc"], n=n)
    else:
        x = np.ones((n, 3), order=layout)
    check_cancellation(x, n)


@pytest.mark.parametrize("n", [1, 7])
@pytest.mark.parametrize("cols", [[1, 2, 3], [4, 0, 2], [4, 0, 4], [2, 2, 2]])
def test_selected_quadratic_cancellation(n, cols):
    # Select from a wider parent so even consecutive columns remain a view.
    x = XtX.from_array(np.ones((n, 5)))
    check_cancellation(x[:, cols], n)
    blocks = XtX.from_blocks([dict(names=[key], values=[np.ones(n)]) for key in "abcde"], n=n)
    check_cancellation(blocks[:, cols], n)


@pytest.mark.parametrize("a, first, second", [
    (2.**485, [2.**54, -1., -1.], 0.),
    (1., [2.**53, 1., 1.], -2.**53),
])
def test_projection_residual_before_the_final_product(a, first, second):
    # Losing the two units in the first projection causes overflow, where the
    # exact value is finite, or cancellation against the second projection.
    V = np.zeros((3, 3))
    V[:, 0] = first
    V[0, 1] = second
    X = np.full((7, 3), a)
    D = XtX.from_array(X)
    F = XtX.from_blocks([dict(names=[key], values=[np.full(7, a)]) for key in "abc"], n=7)
    for A in (X, D, F, D[:, [2, 0, 1]], F[:, [0, 0, 0]]):
        assert_quadratic(XtX.quadratic_diagonal(A, V), X, V)


def test_implicit_zero_times_overflowing_projection():
    # Finite operands: the exact value is 0, not the NaN of 0 * Inf.
    V = np.array([[0., np.finfo(float).max], [0., 0.]])
    X = np.array([[2., 0.], [2., 1.], [2., 0.]])
    x = dict(names=["x"], values=[X[:, 0]])
    f = dict(names=["b"], codes=[0, 1, 0], positions=[1])
    full = XtX.from_blocks([x, f], n=3)
    selected = XtX.from_blocks([f, x], n=3)[:, [1, 0]]
    for A in (X, full, selected):
        assert_array_equal(XtX.quadratic_diagonal(A, V), [0., np.inf, 0.])


def test_antisymmetric_cancellation():
    # [1, 1] @ V rounds to [-h, h], which gives 0. Symmetrizing V first gives 1. Both are within the bound.
    h = 2.**60
    V = np.array([[1., h], [-h, 0.]])
    D = XtX.from_blocks([dict(names=["one"]),
                         dict(names=[f"f{j}" for j in range(128)], codes=np.zeros(5, dtype=int))], n=5)
    W = np.zeros((D.p, D.p))
    W[:2, :2] = V
    for x, v in ((D, W), (D[:, [0, 1]], V), (D[:, [0, 0]], V), (np.ones((5, 2)), V)):
        assert_quadratic(XtX.quadratic_diagonal(x, v), np.asarray(x), v)


def test_round_elementwise_product_before_sum():
    # The first product (1 - e) * (1 + e) rounds to 1 before subtracting 1.
    e = 2.**-27
    a = np.tile([1. - e, -1.], (5, 1))
    V = np.array([[0., 0.], [-1. - e, -1.]])
    for x in (a, XtX.from_array(a[:, ::-1])[:, [1, 0]]):
        assert_array_equal(XtX.quadratic_diagonal(x, V), np.zeros(5))


@pytest.mark.parametrize("dtype, order", [(np.float64, "C"), (np.int64, "C"), (np.int64, "F")])
def test_convert_complete_row_panels(monkeypatch, dtype, order):
    from XtX import _core, _rows

    dense_core = _rows.dense_core

    def bounded(a):
        assert a.shape[0] <= 2
        return dense_core(a)

    monkeypatch.setattr(_core, "block_rows", lambda width: 2)
    monkeypatch.setattr(_rows, "dense_core", bounded)
    a = np.array(np.arange(28).reshape(7, 4) - 10, dtype=dtype, order=order)
    assert_array_equal(XtX.quadratic_diagonal(a, np.eye(4)), (a * a).sum(1))

    names = list("abcd")
    codes = np.arange(7) % 4
    X = XtX.Design(dense=a, names=names)
    Y = XtX.from_blocks([dict(names=names, codes=codes)], n=7)
    s = np.arange(7.) - 2
    cols = [3, 0, 3]
    D = ((s * X - 2 * Y) * (s + 1))[:, cols]
    ref = ((s[:, None] * a - 2 * np.eye(4)[codes]) * (s + 1)[:, None])[:, cols]
    V = np.arange(9.).reshape(3, 3)
    assert_array_equal(XtX.quadratic_diagonal(D, V), ((ref @ V) * ref).sum(1))


def test_one_aligned_covariance_for_all_panels(monkeypatch):
    from XtX import _core

    x = np.arange(28).reshape(7, 4)
    ref = np.arange(16.).reshape(4, 4)
    V = np.ndarray(ref.shape, dtype=float, order="F", buffer=bytearray(ref.nbytes + 1), offset=1)
    V[:] = ref
    seen = []
    rows = _core.rows

    def track(op, spec, operand, *args):
        # An unaligned operand would be recopied inside each native call.
        assert operand.dtype == np.float64 and operand.flags.f_contiguous and operand.flags.aligned
        seen.append(operand)
        return rows(op, spec, operand, *args)

    monkeypatch.setattr(_core, "block_rows", lambda width: 2)
    monkeypatch.setattr(_core, "rows", track)
    assert_array_equal(XtX.quadratic_diagonal(x, V), ((x @ ref) * x).sum(1))
    assert len(seen) > 1 and all(np.shares_memory(a, seen[0]) for a in seen)
    V[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        XtX.quadratic_diagonal(x, V)


@pytest.mark.parametrize("n, p", [(0, 3), (7, 0), (0, 0)])
def test_empty_quadratic(n, p):
    a = np.empty((n, p), dtype=int)
    assert_array_equal(XtX.quadratic_diagonal(a, np.eye(p)), np.zeros(n))


def test_raw_matrix_coercion_preserves_masks_and_rejects_nonreal_entries():
    a = np.ma.array([[1, 2], [3, 4]], mask=[[False, True], [False, False]])
    assert_array_equal(XtX.quadratic_diagonal(a, np.eye(2)), [np.nan, 25.])
    # The masked payload must become NaN before the covariance check.
    V = np.ma.array([[1, "hidden"], [0, 1]], dtype=object, mask=[[False, True], [False, False]])
    with pytest.raises(ValueError, match="finite"):
        XtX.quadratic_diagonal(a, V)
    for bad in (np.array([["1"]]), np.array([[1j]])):
        with pytest.raises(ValueError, match="real numbers"):
            XtX.quadratic_diagonal(bad, np.eye(1))
