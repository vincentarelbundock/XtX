"""Sparse weighted normal equations with two groupings."""

from contextlib import closing
import sqlite3

import numpy as np
import pytest
from scipy import sparse

import XtX


def _run(x, g, h, w, outputs="SB"):
    with XtX.design_fuse() as out:
        n = g.T @ (w * h)
        d = g.T @ w
        b = g.T @ (w * x)
        if "S" in outputs:
            out.output(S=n.T @ (n / d[:, None]))
        if "B" in outputs:
            out.output(B=n.T @ (b / d[:, None]))
        if "N" in outputs:
            out.output(N=n, scaled=n / d[:, None])
    return out


def _data():
    i = np.arange(100)
    x = np.column_stack((np.sin(i), np.cos(i)))
    return x, i // 5, np.array(["z", "a", "q", "w"])[i % 4], (i % 3 + 1).astype(float)


def _reference(x, g, h, w):
    a = np.eye(len(np.unique(g)))[np.unique(g, return_inverse=True)[1]]
    b = np.eye(len(np.unique(h)))[np.unique(h, return_inverse=True)[1]]
    n = a.T @ (w[:, None] * b)
    d = a.T @ w
    return dict(N=n, scaled=n / d[:, None], S=n.T @ (n / d[:, None]),
                B=n.T @ ((a.T @ (w[:, None] * x)) / d[:, None]))


def _check(result, expected):
    for key, value in result.items():
        if key != "B":
            assert sparse.issparse(value)
            value = value.toarray()
        np.testing.assert_allclose(value, expected[key], atol=1e-10)


def test_local():
    x, a, b, w = _data()
    d = XtX.from_array(x)
    g, h = XtX.design_groups(d, a), XtX.design_groups(d, b)
    _check(_run(d, g, h, w, "SBN"), _reference(x, a, b, w))
    with pytest.raises(ValueError, match="one weight"):
        g.T @ (w[1:] * h)


@pytest.mark.parametrize("engine, outputs", [("sqlite", "SBN"), ("duckdb", "S"), ("duckdb", "B"),
                                              ("duckdb", "SB"), ("duckdb", "N")])
def test_remote(engine, outputs):
    model_matrix = pytest.importorskip("formulaic").model_matrix
    db = sqlite3 if engine == "sqlite" else pytest.importorskip("duckdb")
    x, a, b, weights = _data()
    with closing(db.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(x DOUBLE, y DOUBLE, g BIGINT, h VARCHAR, w DOUBLE)")
        con.executemany("INSERT INTO d VALUES (?, ?, ?, ?, ?)",
                        [(float(u), float(v), int(i), str(j), float(w)) for (u, v), i, j, w in zip(x, a, b, weights)])
        con.execute("INSERT INTO d VALUES (NULL, 0, NULL, NULL, NULL)")
        d = model_matrix("~0+x+y", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        w = d.column("w")
        start = len(d._log)
        result = _run(d, g, h, w, outputs)
        if engine == "duckdb" and "N" not in outputs:
            assert len(d._log) == start + 1
            assert d._log[-1].count("GROUPING SETS") == 1
            assert "_metadata" not in vars(g)
            assert (g.G, h.G) == (20, 4)
            np.testing.assert_array_equal(h.counts, [25] * 4)
            assert len(d._log) == start + 1
        _check(result, _reference(x, a, b, weights))


@pytest.mark.parametrize("issue", ["missing", "zero", "infinite"])
def test_guard_scale(issue):
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        field = {"missing": "NULL", "zero": "-1", "infinite": "'Inf'::DOUBLE"}[issue]
        con.execute(f"CREATE TABLE d AS SELECT 1 g, 1 h, 1.0 w, 1 x UNION ALL SELECT 1, 2, {field}, 3")
        d = model_matrix("~0+x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        with pytest.raises(duckdb.InvalidInputException, match="finite and nonzero"):
            _run(d, g, h, d.column("w"))


@pytest.mark.parametrize("key", ["g", "h"])
def test_missing_key(key):
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 2 AS g, i % 3 AS h, 1.0 AS w, i AS x FROM range(9) t(i)")
        con.execute(f"UPDATE d SET {key} = NULL WHERE x = 4")
        d = model_matrix("~0+x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        for outputs in ("S", "B", "SB"):
            with pytest.raises((ValueError, duckdb.Error), match="missing values"):
                _run(d, g, h, d.column("w"), outputs)


def test_reject_unaligned_operands():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 4 AS g, i % 3 AS h, i + 1 AS w, i AS x FROM range(10) t(i)")
        d, other = [model_matrix("~0+x", con.table("d"), materializer=XtX.FormulaicMaterializer) for _ in range(2)]
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        for x, grouping, weights in [(other, h, d.column("w")),
                                      (d, XtX.design_groups(other, "h"), d.column("w")),
                                      (d, h, other.column("w"))]:
            with pytest.raises(ValueError, match="design"):
                _run(x, g, grouping, weights)
        with pytest.raises(TypeError, match="remote weight"):
            g.T @ (np.ones(10) * h)


def test_exact_key_and_signed_weights():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 2 AS g, (2::HUGEINT ** 80)::HUGEINT + i % 4 AS h, "
                    "CASE WHEN i = 0 THEN -1 ELSE 2 END AS w, i AS x FROM range(12) t(i)")
        d = model_matrix("~0+x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        result = _run(d, g, h, d.column("w"))
        i = np.arange(12)
        _check(result, _reference(i[:, None], i % 2, i % 4, np.where(i == 0, -1., 2.)))
        assert list(h.levels["h"]) == [2 ** 80 + j for j in range(4)]


def test_local_sparse_division_uses_only_stored_cells():
    d = XtX.from_array(np.ones((3, 1)))
    g = XtX.design_groups(d, np.arange(3))
    h = XtX.design_groups(d, np.arange(3))

    def scale(w):
        with XtX.design_fuse() as out:
            n = g.T @ (w * h)
            out.output(a=n / (g.T @ w)[:, None])
        return out["a"]

    a = scale(np.array([1e-310, 1., 1.]))
    assert sparse.issparse(a) and a.nnz == 3
    np.testing.assert_array_equal(a.toarray(), np.eye(3))
    with pytest.raises(ValueError, match="finite and nonzero"):
        scale(np.array([0., 1., 1.]))
