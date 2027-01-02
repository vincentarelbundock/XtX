"""A bound step describes output selection without executing it."""
import sqlite3
from contextlib import closing

import numpy as np
import pytest

import XtX


def reductions(X, y):
    return dict(value=np.sum(y), score=X.T @ y, gram=X.T @ X)


def sandwich(score):
    return dict(meat=score.T @ score)


def check(X, y, group, backend):
    plan = XtX.design_compile(reductions, coefficients=None, fixed="y")
    with pytest.raises(TypeError):
        XtX.design_explain(plan)
    step = plan.bind(X, fixed=dict(y=y))
    assert XtX.design_explain(step) == dict(
        backend=backend, grouped=False, outputs=("value", "score", "gram"), stages=1,
        reductions={"value": "sum", "score": "transpose", "gram": "crossprod"})
    assert XtX.design_explain(step, ("gram", "value")) == dict(
        backend=backend, grouped=False, outputs=("gram", "value"), stages=1,
        reductions={"gram": "crossprod", "value": "sum"})
    for bad in ("unknown", (), ("score", "score")):
        with pytest.raises(ValueError):
            XtX.design_explain(step, bad)
    grouped = plan.bind(X, fixed=dict(y=y), by=group)
    assert XtX.design_explain(grouped, "score") == dict(
        backend=backend, grouped=True, outputs=("score",), stages=1, reductions={"score": "transpose"})
    final = plan.bind(X, fixed=dict(y=y), by=group, then=sandwich)
    assert XtX.design_explain(final) == dict(
        backend=backend, grouped=True, outputs=("meat",), stages=2, reductions={"meat": "crossprod"})
    with pytest.raises(ValueError):
        XtX.design_explain(final, "score")
    return final


def test_memory():
    final = check(np.array([[1.], [2.], [3.]]), [3., 1., 2.], [1, 1, 2], "memory")
    np.testing.assert_array_equal(final()["meat"], [[61.]])


def test_duckdb():
    from _frames import design_matrix

    with pytest.importorskip("duckdb").connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1,3,1),(2,1,1),(3,2,2)) t(x,y,g)")
        D = design_matrix("~ 0 + x", con, table="d")
        assert D.p == 1
        before = len(D._log)
        final = check(D, "y", "g", "duckdb")
        assert len(D._log) == before
        np.testing.assert_array_equal(final()["meat"], [[61.]])
        assert len(D._log) == before + 1


def test_sqlite_ordinary_products():
    from _frames import design_matrix

    with closing(sqlite3.connect(":memory:")) as con:
        con.executescript("CREATE TABLE d(x REAL, y REAL); INSERT INTO d VALUES (1, 2), (2, 4), (3, 6)")
        D = design_matrix("~ x", con, table="d")
        y = D.column("y")
        executed = []
        con.set_trace_callback(executed.append)
        beta = np.linalg.solve(D.T @ D, D.T @ y)
        np.testing.assert_allclose(beta, [0, 2], atol=1e-12)
        assert len(executed) == 2
        scaled = D.column("x") * D
        np.testing.assert_allclose(scaled.T @ y, [28, 72])
        with pytest.raises(TypeError, match="DuckDB"):
            XtX.design_prepare(reductions, D, coefficients=None, fixed={"y": "y"})
