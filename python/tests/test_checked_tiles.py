"""The same row tiles feed symmetric and rectangular dense products."""

import numpy as np
import pytest

import XtX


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
    assert gram[0, -1] == rect[0, -1] == -h*h
    np.testing.assert_array_equal(rect[1:-1, :-1], expected[:, -8:])
