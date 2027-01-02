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
        g = XtX.design_groups(d, "k", lazy=True)
        if db is sqlite3:
            assert g.G == 6
        yield d, g, np.column_stack([np.ones(len(i)), x, z, y])


def test_compressed(cells, monkeypatch):
    d, g, x = cells
    y = d.column("y")
    s = g.T @ XtX.column_stack([d, y, y * y])
    transfers = []
    query = g.design._query

    def counted(sql):
        row = query(sql)
        transfers.append(len(row))
        return row

    monkeypatch.setattr(g.design, "_query", counted)
    gram = s.crossprod(columns=slice(None, -1), normalize=0)
    totals = np.sum(s, axis=0)
    assert totals[0] == len(x) and g.G == 6
    assert transfers == [1, 1]
    gram[-1, -1] = totals[-1]
    np.testing.assert_allclose(gram, x.T @ x, atol=1e-10)


def test_reordered(cells):
    d, g, x = cells
    cols = [2, 1, 1]
    s = XtX.design_statistic(d, "sum", by=g).values
    gram = s.crossprod(columns=cols, normalize=0)
    np.testing.assert_allclose(gram, x[:, cols].T @ x[:, cols])
    with pytest.raises(IndexError):
        s.crossprod(columns=[3])
    with pytest.raises(ValueError):
        s.crossprod(normalize=[0, 1])


def test_invalid_denominator(cells):
    d, g, x = cells
    with np.errstate(invalid="ignore", divide="ignore"):
        s = g.T @ d
        out = dict(gram=s.crossprod(normalize=1))
        plain = np.asarray(g.T @ d)
        z = plain / np.sqrt(plain[:, 1, None])
        np.testing.assert_allclose(out["gram"], z.T @ z)


def test_missing_column_and_total(cells):
    d, g, x = cells
    y = d.column("CASE WHEN k = 2 THEN NULL ELSE y END")
    s = g.T @ XtX.column_stack([d, y])
    out = dict(gram=s.crossprod(normalize=0), total=s.sum(axis=0)[-1])
    np.testing.assert_allclose(out["gram"][:3, :3], x[:, :3].T @ x[:, :3])
    assert np.isnan(out["gram"][:, 3]).all() and np.isnan(out["gram"][3]).all()
    assert np.isnan(out["total"])


def test_local_equivalent():
    i = np.arange(20)
    x = np.column_stack((np.ones(20), i % 3))
    d, y = XtX.from_array(x), np.sin(i)
    g = XtX.design_groups(d, i % 3)
    s = g.T @ XtX.column_stack([d, y, y * y])
    a = s[:, :-1] / np.sqrt(s[:, :1])
    out = dict(gram=a.T @ a, n=s[:, 0].sum(), yy=s[:, -1].sum())
    out["gram"][-1, -1] = out["yy"]
    z = np.column_stack([x, y])
    np.testing.assert_allclose(out["gram"], z.T @ z, atol=1e-10)
    assert out["n"] == 20
