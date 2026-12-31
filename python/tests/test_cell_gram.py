"""An explicit grouped table compressed into a normalized Gram and totals."""
from contextlib import closing
import sqlite3

import numpy as np
import pytest

import XtX


@pytest.fixture(params=["duckdb", "sqlite"])
def cells(request):
    model_matrix = pytest.importorskip("formulaic").model_matrix
    db = sqlite3 if request.param == "sqlite" else pytest.importorskip("duckdb")
    i = np.arange(75)
    x, z, y = i % 3, i % 2, np.sin(i)
    with closing(db.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(x INTEGER, z INTEGER, y DOUBLE, k INTEGER)")
        con.executemany("INSERT INTO d VALUES (?, ?, ?, ?)", np.column_stack((x, z, y, i % 6)).tolist())
        d = model_matrix("~ x + z", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
        g = XtX.design_groups(d, "k")
        if db is sqlite3:
            assert g.G == 6
        yield d, g, np.column_stack([np.ones(len(i)), x, z, y])


def test_compressed(cells):
    d, g, x = cells
    y = d.column("y")
    with XtX.design_fuse() as out:
        s = g.T @ XtX.column_stack([d, y, y * y])
        a = s[:, :-1] / np.sqrt(s[:, :1])
        result = dict(gram=a.T @ a, n=s[:, 0].sum(), yy=np.sum(s[:, -1]), groups=g.G)
        plan = out.explain(result, analyze=True)
        out.output(**result)
    assert "compressed Gram" in plan["optimizations"]
    # The Gram and the two totals each transfer one row.
    assert [q["host_rows"] for q in plan["statements"]] == [1, 1, 1]
    assert out["n"] == len(x) and out["groups"] == 6
    out["gram"][-1, -1] = out["yy"]
    np.testing.assert_allclose(out["gram"], x.T @ x, atol=1e-10)


def test_reordered(cells):
    d, g, x = cells
    cols = [2, 1, 1]
    with XtX.design_fuse() as out:
        s = XtX.design_statistic(d, "sum", by=g).values
        a = s[:, cols] / np.sqrt(s[:, 0])[:, None]
        plan = out.explain(a.T @ a, details=True)
        out.output(gram=a.T @ a)
    assert "compressed Gram" in plan["optimizations"]
    np.testing.assert_allclose(out["gram"], x[:, cols].T @ x[:, cols])


def test_invalid_denominator(cells):
    d, g, x = cells
    with np.errstate(invalid="ignore", divide="ignore"):
        with XtX.design_fuse() as out:
            s = g.T @ d
            a = s / np.sqrt(s[:, 1, None])
            out.output(gram=a.T @ a)
        plain = np.asarray(g.T @ d)
        z = plain / np.sqrt(plain[:, 1, None])
        np.testing.assert_allclose(out["gram"], z.T @ z)


def test_different_sources_and_vector_scaling(cells):
    d, g, x = cells
    with XtX.design_fuse() as out:
        s, t = g.T @ d, g.T @ d.column("y")[:, None]
        for a in (s / np.sqrt(t[:, :1]), s / np.sqrt(s[:, 0])):
            assert "compressed Gram" not in out.explain(a.T @ a, details=True)["optimizations"]


def test_missing_column_and_total(cells):
    d, g, x = cells
    y = d.column("CASE WHEN k = 2 THEN NULL ELSE y END")
    with XtX.design_fuse() as out:
        s = g.T @ XtX.column_stack([d, y])
        a = s / np.sqrt(s[:, 0][:, None])
        out.output(gram=a.T @ a, total=s[:, -1].sum())
    np.testing.assert_allclose(out["gram"][:3, :3], x[:, :3].T @ x[:, :3])
    assert np.isnan(out["gram"][:, 3]).all() and np.isnan(out["gram"][3]).all()
    assert np.isnan(out["total"])


def test_local_equivalent():
    i = np.arange(20)
    x = np.column_stack((np.ones(20), i % 3))
    d, y = XtX.from_array(x), np.sin(i)
    g = XtX.design_groups(d, i % 3)
    with XtX.design_fuse() as out:
        s = g.T @ XtX.column_stack([d, y, y * y])
        a = s[:, :-1] / np.sqrt(s[:, :1])
        out.output(gram=a.T @ a, n=s[:, 0].sum(), yy=s[:, -1].sum())
    out["gram"][-1, -1] = out["yy"]
    z = np.column_stack([x, y])
    np.testing.assert_allclose(out["gram"], z.T @ z, atol=1e-10)
    assert out["n"] == 20
