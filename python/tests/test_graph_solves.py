"""Adjacent calls can share a host solve without changing shapes or ownership."""
import numpy as np
import pytest

import XtX


def test_shared_solve(monkeypatch):
    x = np.arange(12.).reshape(6, 2)
    d = XtX.from_array(x)
    b = np.array([1., 5.])
    B = np.eye(2)
    calls = []
    solve = np.linalg.solve
    with XtX.design_fuse() as block:
        a = d.T @ d
        block.output(v=solve(a, b), u=solve(a, b[:, None]), m=solve(a, B), gram=a)

        def count(a, b):
            calls.append(b.shape)
            return solve(a, b)

        monkeypatch.setattr(np.linalg, "solve", count)
    assert calls == [(2, 4)]
    for name, rhs in zip("vum", [b, b[:, None], B]):
        assert block[name].shape == rhs.shape
        np.testing.assert_allclose(block[name], solve(x.T @ x, rhs))
    block["v"][:] = 0
    np.testing.assert_allclose(block["u"], solve(x.T @ x, b[:, None]))


def test_fallback_solve():
    g = np.diag([1., 4.])
    d = XtX.from_array(np.diag([1., 2.]))
    b = np.array([1., 5.])
    with XtX.design_fuse() as out:
        a = d.T @ d
        x = np.linalg.solve(a, b)
        out.output(x=x, y=np.linalg.solve(a, x), z=np.linalg.solve(a, b+1j))
    np.testing.assert_allclose(out["y"], np.linalg.solve(g, np.linalg.solve(g, b)))
    np.testing.assert_allclose(out["z"], np.linalg.solve(g, b+1j))
    with pytest.raises(np.linalg.LinAlgError):
        with XtX.design_fuse() as out:
            a = out.input(np.zeros((2, 2)))
            out.output(x=np.linalg.solve(a, b), y=np.linalg.solve(a, b[:, None]))
    with pytest.raises(ValueError):
        with XtX.design_fuse() as out:
            a = d.T @ d
            out.output(x=np.linalg.solve(a, b), y=np.linalg.solve(a, np.ones(3)))
