"""Prediction variances from caller-supplied triangular factors."""
import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix


@pytest.mark.parametrize("threads", [1, 4])
def test_factor_diagonal(threads):
    rng = np.random.default_rng(15)
    n = 35017
    d = design_matrix("~ x*g", pd.DataFrame(dict(x=rng.normal(size=n), g=rng.choice(list("abcd"), n))))
    x = np.asarray(d)
    p = x.shape[1]
    pivot = rng.permutation(p)
    q, r = np.linalg.qr(x[:, pivot])
    expected = (q*q).sum(axis=1)
    solved = np.linalg.solve(r.T, np.asarray(d)[:, pivot].T)
    np.testing.assert_allclose(np.sum(solved**2, axis=0), expected)
    orig = r.copy()
    old = XtX.options(threads=threads)
    try:
        for a in (d, x, XtX.from_array(x), np.ascontiguousarray(x)):
            np.testing.assert_allclose(XtX._design.quadratic_diagonal(a, factor=r, pivot=pivot), expected)
        np.testing.assert_allclose(XtX._design.quadratic_diagonal(x[::-2], factor=r, pivot=pivot), expected[::-2])
        with XtX.design_fuse() as out:
            u = np.linalg.cholesky(d.T @ d).T
            out.output(se=np.sqrt(XtX._design.quadratic_diagonal(d, factor=u)), fit=d @ np.ones(p))
        np.testing.assert_allclose(out["se"], np.sqrt(expected))
        np.testing.assert_allclose(out["fit"], x.sum(axis=1))
        np.testing.assert_array_equal(r, orig)
    finally:
        XtX.options(**old)


def test_factor_boundaries():
    f = XtX._design.quadratic_diagonal
    x = np.eye(2)
    for r in (np.zeros((2, 2)), np.ones((2, 2)), np.diag([np.inf, 1]), np.eye(3)):
        with pytest.raises(ValueError, match="factor"):
            f(x, factor=r)
    for pivot in ([1, 1], [2, 0], [0.1, 1], [0], [-1, 0]):
        with pytest.raises(ValueError, match="pivot"):
            f(x, factor=x, pivot=pivot)
    with pytest.raises(ValueError):
        f(x, x, factor=x)
    np.testing.assert_array_equal(f(np.empty((3, 0)), factor=np.empty((0, 0))), np.zeros(3))
    assert f(x[:0], factor=x).size == 0
    np.testing.assert_allclose(f(x, factor=np.diag([1, -1e-12])), [1, 1e24])


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("formula", ["~ g*h", "~ g+h", "~ g*x", "~ g+h+x"])
def test_factor_row_identity(threads, formula):
    rng = np.random.default_rng(1723)
    n = 4200
    frame = pd.DataFrame(dict(g=rng.choice(list("abcde"), n), h=rng.choice(list("abcdefg"), n),
                              x=rng.normal(size=n)))
    d = design_matrix(formula, frame)
    perm = rng.permutation(d.p)
    a = rng.normal(size=(d.p, d.p))
    u = np.linalg.cholesky(a.T @ a + np.eye(d.p)).T
    old = XtX.options(threads=threads)
    try:
        for obj in (d, d[rng.integers(0, n, 870)], d * rng.normal(size=n)):
            x = np.asarray(obj)
            z = np.linalg.solve(u.T, x[:, perm].T)
            with XtX.design_fuse() as block:
                block.output(h=XtX._design.quadratic_diagonal(obj, factor=u, pivot=perm))
            np.testing.assert_allclose(block["h"], (z*z).sum(axis=0))
    finally:
        XtX.options(**old)


def test_factor_codes_can_change():
    d = design_matrix("~ g", pd.DataFrame(dict(g=list("abcabcabc"))))
    u = np.diag([1., 2., 3.])
    before = XtX._design.quadratic_diagonal(d, factor=u)
    codes = d._structure.terms[1].components[0].codes
    codes[0] = codes[1]
    after = XtX._design.quadratic_diagonal(d, factor=u)
    assert after[0] == before[1] != before[0]
    np.testing.assert_array_equal(after[1:], before[1:])


@pytest.mark.parametrize("threads", [1, 4])
def test_factor_closed_and_coupled_rows(threads):
    # Interleave groups within every panel. R has non-contiguous independent
    # blocks, and a pivot changes the order of each block's entries.
    rng = np.random.default_rng(935)
    n = 12007
    df = pd.DataFrame(dict(g=rng.integers(0, 23, n).astype(str),
                           x=rng.normal(size=n), y=rng.normal(size=n)))
    d = design_matrix("~ 0 + g + g:x + g:y", df)
    pivot = rng.permutation(d.p)
    x = np.asarray(d)[:, pivot]
    r = np.linalg.cholesky(x.T @ x).T.copy()
    old = XtX.options(threads=threads)
    try:
        for coupled in (False, True):
            if coupled:
                # A dependency from the first block to a different group.
                j = np.flatnonzero((x[x[:, 0] != 0] == 0).all(axis=0))[0]
                r[0, j] = -7
            z = np.linalg.solve(r.T, x.T)
            with XtX.design_fuse() as graph:
                graph.output(h=XtX._design.quadratic_diagonal(d, factor=r, pivot=pivot))
            np.testing.assert_allclose(graph["h"], (z*z).sum(axis=0), rtol=1e-12)
    finally:
        XtX.options(**old)


def test_factor_exact_dependency():
    # A tiny edge is significant when the next diagonal is just as small.
    df = pd.DataFrame(dict(g=list("abcacb"), x=np.arange(6, dtype=float)))
    d = design_matrix("~ 0 + g + g:x", df)
    r = np.eye(d.p)
    r[0, 1] = r[1, 1] = 1e-100
    result = XtX._design.quadratic_diagonal(d, factor=r)
    np.testing.assert_allclose(result, [2., 1e200, 5., 11., 17., 1e200], rtol=1e-14)
