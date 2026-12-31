"""SQL previews must not execute a query. Analysis should run each output once."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from formulaic import model_matrix

import XtX


def _design(con, formula):
    return model_matrix(formula, con, materializer=XtX.FormulaicMaterializer,
                        materializer_params={"table": "d"})


def test_explain_translated_and_cached():
    with closing(sqlite3.connect(":memory:")) as con:
        con.executescript("CREATE TABLE d(x REAL, y REAL); INSERT INTO d VALUES (1, 2), (2, 4), (3, 6)")
        d = _design(con, "~ x")
        y = d.column("y")
        executed = []
        con.set_trace_callback(executed.append)
        with XtX.design_fuse() as out:
            beta = np.linalg.solve(d.T @ d, d.T @ y)
            unused = y.sum()
            out.output(beta=beta)
            details = out.explain(beta, details=True)
            assert not executed
            assert details["operations"] == out.explain(beta)
            assert details["pending"] == [beta.number]
            assert details["operations"][unused.number][-1] < 0
            assert len(details["statements"]) == 2
            for statement in details["statements"]:
                assert statement["source_references"] == 1 and statement["ctes"] >= 1
                assert statement["host_rows"] is None and statement["host_bytes"] is None
            measured = out.explain(beta, analyze=True)
            assert [r["sql"] for r in measured["statements"]] == executed == [
                s["sql"] for s in details["statements"]]
            assert all(r["host_rows"] == 1 and r["host_bytes"] > 0 for r in measured["statements"])
            assert not measured["pending"]
            assert not out.explain(beta, analyze=True)["statements"]
        assert len(executed) == 2
        np.testing.assert_allclose(out["beta"], [0, 2], atol=1e-12)


def test_explain_shows_the_product_of_a_scaled_design():
    with closing(sqlite3.connect(":memory:")) as con:
        con.executescript("CREATE TABLE d(x REAL, y REAL); INSERT INTO d VALUES (1, 2), (2, 4), (3, 6)")
        d = _design(con, "~ x")
        scaled, y = d.column("x") * d, d.column("y")
        with XtX.design_fuse() as out:
            product = scaled.T @ y
            out.output(product=product)
            plan, n = out.explain(product, details=True), len(d._log)
            assert not plan["pending"]
        assert [s["sql"] for s in plan["statements"]] == [d._con.translate(q) for q in d._log[n:]]
        np.testing.assert_allclose(out["product"], [28, 72])


def test_explain_waits_for_levels():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i AS x, CAST(i % 2 AS VARCHAR) AS f FROM range(10) t(i)")
        d = _design(con, "~ f + x")
        with XtX.design_fuse() as out:
            gram = d.crossprod()
            out.output(gram=gram)
            n = len(d._log)
            plan = out.explain(gram, details=True)
            assert not plan["statements"] and plan["pending"] == [gram.number]
            assert len(d._log) == n
            actual = out.explain(gram, analyze=True)
            assert [s["sql"] for s in actual["statements"]] == d._log[n:]
        assert out["gram"].shape == (3, 3)


def test_explain_local():
    d = XtX.from_array(np.eye(2))
    with XtX.design_fuse() as out:
        gram = d.crossprod()
        out.output(gram=gram)
        assert not out.explain(gram, details=True)["statements"]
        assert not out.explain(gram, analyze=True)["statements"]
    np.testing.assert_array_equal(out["gram"], np.eye(2))
