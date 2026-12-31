import numpy as np
import pytest

import XtX


def test_diagonals_use_standard_public_syntax():
    for name in ("gram_diagonal", "quadratic_diagonal"):
        assert name not in XtX.__all__
        assert not hasattr(XtX, name)
    x = np.arange(12., dtype=float).reshape(4, 3)
    d = XtX.from_array(x)
    w = np.array([1., -2., 0., 3.])
    v = np.arange(9.).reshape(3, 3)
    with XtX.design_fuse() as out:
        out.output(squares=np.diag(d.crossprod(weights=w)), variance=np.diag(d @ v @ d.T))
    np.testing.assert_allclose(out["squares"], (w[:, None] * x**2).sum(axis=0))
    np.testing.assert_allclose(out["variance"], ((x @ v) * x).sum(axis=1))


@pytest.mark.parametrize("extract", [np.diag, np.diagonal])
@pytest.mark.parametrize("weighted", [False, True])
def test_project_then_fuse(extract, weighted):
    rng = np.random.default_rng(33)
    X = np.asfortranarray(rng.normal(size=(4003, 9)))
    d = XtX.from_array(X)
    w, y = rng.normal(size=(2, len(X)))
    weights = w if weighted else None
    expected = X.T @ (w[:, None]*X if weighted else X)
    with XtX.design_fuse() as f:
        G = d.crossprod(weights=weights)
        a = extract(G)
        z = dict(diag=a, rhs=d.T @ y, cols=d.sum(), direct=XtX._diagonals.gram_diagonal(d, weights=weights))
        stages, steps = f._plan(f._state(z))
        assert stages[G.number] == -1
        assert [s for s, _ in steps] == ["panel", "copy", "collect"]
        got = f.compute(z)
        assert not got["diag"].flags.writeable
        assert got["direct"].flags.writeable
        np.testing.assert_allclose(got["diag"], expected.diagonal())
        np.testing.assert_allclose(got["direct"], expected.diagonal())
        np.testing.assert_allclose(got["rhs"], X.T @ y)
        np.testing.assert_allclose(got["cols"], X.sum(axis=0))
        # A later request must still see a complete Gram.
        np.testing.assert_allclose(f.compute(G), expected)


def test_materialized_gram_and_other_consumers():
    X = np.asfortranarray(np.arange(60.).reshape(20, 3))
    d = XtX.from_array(X)
    with XtX.design_fuse() as f:
        G = d.crossprod()
        a = np.diag(G)
        full = f.compute(G)
        full[0, 0] = -99
        assert f.compute(a)[0] == -99
    with XtX.design_fuse() as f:
        G = d.T @ d
        f.output(G=G, diag=np.diag(G), off=np.diag(G, 1))
    # Block outputs are independent even when NumPy would return a view.
    assert not np.shares_memory(f["G"], f["diag"])
    np.testing.assert_allclose(f["diag"], np.diag(X.T @ X))
    np.testing.assert_allclose(f["off"], np.diag(X.T @ X, 1))
    with XtX.design_fuse() as f:
        f.output(a=np.diag(d.T @ d))
    np.testing.assert_allclose(f["a"], np.diag(X.T @ X))
    assert not f["a"].flags.writeable
