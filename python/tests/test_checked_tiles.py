"""The same row tiles feed symmetric and rectangular dense products."""

import numpy as np
import pytest

import XtX
from _sums import assert_sums


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("p", [255, 257])
def test_dense_tiles_across_panel_capacity(p, threads):
    # An exact integer reference for the whole interior, independent of
    # BLAS. The two outer columns cancel across the first and last tiles.
    n = 1051
    basis = np.random.default_rng(p).integers(-5, 6, size=(7, p - 2))
    rows = np.arange(n) % len(basis)
    x = np.zeros((n, p), order="F")
    x[:, 1:-1] = basis[rows]
    h = 2.**-27
    x[[0, -1], 0] = [1 + h, -1]
    x[[0, -1], -1] = [1 - h, 1]
    expected = basis.T @ (np.bincount(rows)[:, None] * basis)
    d = XtX.from_array(x)
    old = XtX.options(threads=threads)
    try:
        gram = d.crossprod()
        other = XtX.from_array(x[:, -9:].copy(order="F"))
        rect = d.crossprod(other)
    finally:
        XtX.options(**old)
    np.testing.assert_array_equal(gram, gram.T)
    np.testing.assert_array_equal(gram[1:-1, 1:-1], expected)
    for cell in (gram[0, -1], rect[0, -1]):
        assert_sums(cell, x[:, 0], x[:, -1])
    np.testing.assert_array_equal(rect[1:-1, :-1], expected[:, -8:])


@pytest.mark.parametrize("threads", [1, 4])
def test_short_final_panel_and_late_weight_sign_change(threads):
    # A final 704-row panel is longer than each half of the full panels.
    # Only its last row has negative weight. Two large dot terms cancel
    # across panels. The exact sum is below the rounding of each of them.
    n = 65536 + 704
    h = 2.**-27
    x = np.zeros((n, 3), order="F")
    x[:, 2] = 1.
    x[0, :2] = (1. + h, 1. - h)
    x[-1, :2] = 1.
    w = np.ones(n)
    w[-1] = -1.
    old = XtX.options(threads=threads)
    try:
        gram = XtX.from_array(x).crossprod(weights=w)
    finally:
        XtX.options(**old)
    np.testing.assert_array_equal(gram, gram.T)
    assert_sums(gram[0, 1], x[:, 0], x[:, 1], w)
    np.testing.assert_array_equal(gram[2], [h, -h, n - 2])
