"""Position-wise shifts and scalings before a product."""

import numpy as np
import pytest

import XtX


def _check(d, x):
    stats = np.array([2, 4])
    for op, ref in [("-", x - stats), ("+", x + stats), ("*", x * stats), ("/", x / stats)]:
        n = len(getattr(d, "_log", []))
        z = XtX.design_sweep(d, stats, op)
        assert len(getattr(d, "_log", [])) == n
        np.testing.assert_allclose(z.T @ z, ref.T @ ref)
    with XtX.design_fuse() as out:
        centered = XtX.design_sweep(d, d.mean(axis=0))
        scaled = XtX.design_sweep(centered, stats, "/")
        out.output(gram=scaled.T @ scaled)
    expected = (x - x.mean(axis=0)) / stats
    np.testing.assert_allclose(out["gram"], expected.T @ expected)


def test_local():
    x = np.array([[1., -3.], [2., 5.], [3., 0.], [4., 7.]])
    _check(XtX.from_array(x), x)
    _check(x, x)
    with pytest.raises(ValueError, match="one value per column"):
        XtX.design_sweep(x, [1])
    with pytest.raises(ValueError, match="must be one of"):
        XtX.design_sweep(x, [1, 1], "^")
    with pytest.raises(ValueError, match="numeric vector"):
        XtX.design_sweep(x, [[1, 2]])


def test_remote():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(x INTEGER, z INTEGER)")
        con.execute("INSERT INTO d VALUES (1, -3), (2, 5), (3, 0), (4, 7)")
        d = model_matrix("~ 0 + x + z", con.table("d"), materializer=XtX.FormulaicMaterializer)
        _check(d, np.array([[1., -3.], [2., 5.], [3., 0.], [4., 7.]]))
        design = model_matrix("~ x * C(z)", con.table("d"), materializer=XtX.FormulaicMaterializer)
        x = np.asarray(model_matrix("~ x * C(z)", con.execute("SELECT * FROM d").df()))
        shifts = np.arange(x.shape[1])
        z = XtX.design_sweep(design, shifts)
        np.testing.assert_allclose(z.T @ z, (x - shifts).T @ (x - shifts))
