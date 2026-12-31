"""PYTHONPATH=.dispatch:notes/dispatch python/.venv/bin/python -m pytest -q notes/dispatch/prototypes/check.py"""
import copy
import gc
import os
import pickle
import weakref
from operator import matmul

import duckdb
from formulaic import model_matrix
import numpy as np
import pandas as pd
import pytest
import scipy.linalg as la

import XtX
from XtX import _remote
from g3 import update, view, clone, pandas_view, alias
import runpy
_module = runpy.run_path("notes/dispatch/prototypes/pending.py")  # the R prototype also builds pending.so
Waiting, logistic_step = _module["Waiting"], _module["logistic_step"]


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    old = XtX.options(threads=1)
    monkeypatch.setattr(_remote, "_LOG_SQL", True)
    try:
        yield
    finally:
        XtX.options(**old)


def make(con):
    con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1., 2.), (2., 3.), (3., 7.)) AS t(x,y)")
    X = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer,
                     materializer_params={"table": "d"}).__wrapped__
    assert X.p == 2
    return X


@pytest.fixture
def design():
    with duckdb.connect(config={"threads": 1}) as con:
        yield make(con)


def gram(X):
    return Waiting(X, (2, 2), "X.T @ X", matmul, X.T, X)


def rhs(X):
    return Waiting(X, (2,), "X.T @ y", matmul, X.T, X.column("y"))


def test_ask_before_read(design):
    X = design
    start = len(X._log)
    G, r = gram(X), rhs(X)
    assert (G.shape, G.size, G.ndim, G.dtype, len(G)) == ((2, 2), 4, 2, float, 2)
    assert r.shape == (2,)
    assert len(X._log) == start
    np.testing.assert_allclose(np.linalg.solve(G, r), [-1, 2.5])
    np.testing.assert_equal(r.value(), [12, 29])
    assert len(X._log) == start + 1
    assert G.compute is G._queue is r.compute is r._queue is None
    np.linalg.inv(gram(X))
    list(rhs(X))
    assert len(X._log) == start + 3


def test_logistic(design):
    X = design
    y = X.column("y") / 8
    b = np.array([.2, .05])
    start = len(X._log)
    expected = logistic_step(X, y, b, False)
    assert len(X._log) == start + 2
    np.testing.assert_allclose(logistic_step(X, y, b, True), expected)
    assert len(X._log) == start + 3


def test_dropped(design):
    X = design
    start = len(X._log)
    g = gram(X)
    r = rhs(X)
    ref = weakref.ref(r)
    del r
    gc.collect()
    assert ref() is None and len(g._queue.batch) == 1
    assert g[1, 0] == 6
    assert len(X._log) == start + 1


def test_isolated(design):
    with duckdb.connect(config={"threads": 1}) as con:
        other = make(con)
        other._con.execute("UPDATE d SET y=0")
        a = rhs(design)
        b = rhs(other)
        start = len(other._log)
        assert a[0] == 12
        assert len(other._log) == start
        assert b[0] == 0


def test_bad_sql(design):
    X = design
    bad = X.column("CAST('bad' || CAST(x AS VARCHAR) AS DOUBLE)")
    start = len(X._log)
    r = Waiting(X, (2,), "X.T @ bad", matmul, X.T, bad)
    G = gram(X)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="X.T @ bad: .*Conversion"):
            r[0]
    assert G[1, 1] == 14
    assert len(X._log) == start + 3


def test_closed(design):
    X = design
    g, r = gram(X), rhs(X)
    start = len(X._log)
    X._con.close()
    for obj, label in ((g, "X.T @ X"), (r, "X.T @ y")):
        for _ in range(2):
            with pytest.raises(RuntimeError, match=label + ": .*Connection"):
                np.asarray(obj)
    assert len(X._log) == start + 1


@pytest.mark.parametrize("cause", [KeyboardInterrupt(), duckdb.InterruptException("interrupted")])
def test_interrupt(design, monkeypatch, cause):
    X = design
    g, r = gram(X), rhs(X)
    calls = []

    def stop(sql):
        calls.append(sql)
        raise cause

    with monkeypatch.context() as patch:
        patch.setattr(X, "_query_now", stop)
        with pytest.raises(KeyboardInterrupt):
            g[0]
    assert len(calls) == 1
    assert len(g._queue.batch) == 2
    np.testing.assert_allclose(np.linalg.solve(g, r), [-1, 2.5])


def test_recursion(design):
    X = design
    a = Waiting(X, (2,), "callback", lambda: np.asarray(a))
    b = rhs(X)
    with pytest.raises(RuntimeError, match="callback: .*recursive"):
        np.asarray(a)
    assert b[1] == 29
    assert gram(X)[0, 0] == 3


def test_pickle(design):
    g, r = gram(design), rhs(design)
    copy_g = pickle.loads(pickle.dumps(g))
    assert type(copy_g) is np.ndarray
    design._con.close()
    np.testing.assert_equal(copy_g, [[3, 6], [6, 14]])
    assert r[1] == 29


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_fork(design):
    g = gram(design)
    pid = os.fork()
    if pid == 0:
        try:
            g[0, 0]
        except RuntimeError as e:
            os._exit(0 if "parent process" in str(e) else 1)
        except BaseException:
            os._exit(2)
        os._exit(3)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert g[0, 0] == 3


def test_scalar(design):
    X = design
    a = Waiting(X, (), "y.sum()", X.column("y").sum)
    b = Waiting(X, (), "x.mean()", X.column("x").mean)
    assert float(a) == 12 and bool(a)
    assert float(b) == 2


def reshape(a):
    a.shape = (2, 2, 1)
    return a[0], np.shape(a)


def modify_flat(a):
    a.flat = 0
    return np.sum(a)


def alias_reshape(a):
    b = np.asarray(a)
    b.shape = (2, 2, 1)
    return a.shape


def copyto(a):
    np.copyto(a, np.zeros((2, 2)))
    return np.mean(a)


def masked(a):
    return np.ma.masked_greater(a, 5).sum()


def polars(a):
    import polars as pl
    return pl.DataFrame(a).to_numpy()


def scipy_out(a):
    return la.solve(a, [1., 2.])


def pandas_series(a):
    return pd.Series(a[0]).sum()


def test_consumers(design):
    checks = [np.linalg.inv, np.diag, np.trace, np.linalg.eigvalsh, np.linalg.cholesky,
              np.linalg.det, np.linalg.norm, np.mean, np.asarray, np.array, np.sum,
              lambda a: np.linalg.solve(a, [1., 2.]), lambda a: a @ a, lambda a: np.eye(2) @ a,
              lambda a: np.concatenate([a, a]), lambda a: np.where(a > 2, a, 0),
              lambda a: np.einsum("ij,jk->ik", a, a), lambda a: a.T, lambda a: list(a),
              la.inv, la.cholesky, scipy_out, lambda a: pd.DataFrame(a).to_numpy(), pandas_view,
              alias, clone, view, update, lambda a: pickle.loads(pickle.dumps(a)),
              lambda a: isinstance(a, np.ndarray), polars, reshape, modify_flat, alias_reshape,
              copyto, masked, copy.copy, copy.deepcopy, pandas_series]
    problems = []
    for i, check in enumerate(checks):
        a = gram(design)
        ref = check(design.T @ design)
        try:
            np.testing.assert_equal(check(a), ref)
        except Exception as e:
            problems.append((i, check.__name__, type(e).__name__, str(e)))
    print("consumer checks", len(checks), problems)
    assert [p[0] for p in problems] == [29, 30]


def test_row_order_cancellation():
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("""CREATE TABLE d AS SELECT * FROM (VALUES ('a', 1e17), ('b', -1e17), ('a', 1.))
                       AS t(f,y)""")
        X = model_matrix("~ f", con, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "d"}).__wrapped__
        assert X.p == 2
        y = X.column("y")
        expected = y.sum()
        start = len(X._log)
        a = Waiting(X, (), "y.sum()", y.sum)
        b = Waiting(X, (2,), "X.T @ y", matmul, X.T, y)
        got = float(a)
        print("fused cancellation", expected, got, np.asarray(b), X._log[start:])
        assert expected == 1
        assert got == expected


def test_centered(design):
    y = design.column("y")
    center = Waiting(design, (), "y.mean()", y.mean)
    assert ((y - center) ** 2).sum() == ((y - y.mean()) ** 2).sum()


def test_more_consumers(design):
    def arr(a):
        return np.array([a, a])

    def stack(a):
        return np.stack([a, a])

    def mask(a):
        return np.ma.array(a, mask=[[True, False], [False, False]]).sum()

    def mask_a(a):
        return (np.ma.array([2., 3.], mask=[True, False]) * a).sum()

    def a_mask(a):
        return (a * np.ma.array([2., 3.], mask=[True, False])).sum()

    def at(a):
        np.add.at(a, [0, 0], 3)
        return np.array(a)

    def put(a):
        np.put(a, [2], 42.)
        return np.array(a)

    def out(a):
        b = np.add(a, 1, out=a)
        b[0, 0] = 87
        return np.array(a)

    def copy_dict(a):
        d = copy.deepcopy({"a": a, "b": [a, a]})
        d["b"][1][1, 1] = 13.
        return d["a"][1, 1]

    def frame(a):
        df = pd.DataFrame(a, copy=False)
        df.iloc[1, 0] = 73
        return a[1, 0]

    def transposed(a):
        v = a.T
        v[1, 0] = 44.
        return a[0, 1]

    def view_ufunc(a):
        v = a[:, 1]
        np.add(a, a, out=a)
        return v

    def npview(a):
        v = np.array(a, copy=False)
        v[1, 1] += 3.
        return a[1, 1]

    def inplace(a):
        v = a
        a *= 3.
        v[0, 1] = 7.
        return a[0, 1]

    def series(a):
        s = pd.Series(a, copy=False)
        a[0] = 42.
        return s.to_numpy()

    def series_edit(a):
        s = pd.Series(a, copy=False)
        s.iloc[0] = 43.
        return a[0]

    def dict_frame(a):
        df = pd.DataFrame({"a": a}, copy=False)
        a[1] = 42.
        return df.to_numpy()

    def nested(a):
        return pd.DataFrame([a, a]).to_numpy()

    def series_op(a):
        return (pd.Series([1., 2.]) + a).to_numpy()

    def reverse_op(a):
        return np.asarray(a + pd.Series([1., 2.]))

    def concat(a):
        return np.block([[a, a], [a, a]])

    def typed(a):
        a.dtype = np.int64
        return np.sum(a)

    def msort(a):
        return np.sort(a, axis=0)

    def alias_mapped(a):
        d = {"a": a}
        d["a"] += 5
        return np.asarray(a)

    matrices = [arr, stack, mask, mask_a, a_mask, at, put, out, copy_dict, frame, transposed, view_ufunc,
                npview, inplace, concat, typed, msort, alias_mapped]
    vectors = [series, series_edit, dict_frame, series_op, reverse_op, nested, arr, stack, concat, msort]
    problems = []
    for form, reference, checks in [(gram, lambda: design.T @ design, matrices),
                                    (rhs, lambda: design.T @ design.column("y"), vectors)]:
        for check in checks:
            try:
                ref = check(reference())
            except Exception as e:
                print("invalid reference", form.__name__, check.__name__, repr(e))
                continue
            a = form(design)
            try:
                np.testing.assert_equal(check(a), ref)
            except Exception as e:
                problems.append((form.__name__, check.__name__, repr(e)))
    print("extra consumers", len(matrices) + len(vectors), problems)
    assert not problems


@pytest.mark.parametrize("duplicate", [copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])
def test_roundtrip_alias(design, duplicate):
    def update_alias(a):
        record = duplicate({"original": a, "view": np.asarray(a)})
        record["view"][0, 0] = 71.
        return record["original"][0, 0]

    assert update_alias(gram(design)) == update_alias(design.T @ design)


def test_same_keys(design):
    X = design
    y = X.column("y")
    start = len(X._log)
    a = Waiting(X, (), "y.sum()", y.sum)
    b = Waiting(X, (), "y.mean()", y.mean)
    assert float(a) == 12
    assert float(b) == 4
    assert len(X._log) == start + 1


def test_fill_resize(design):
    def mutate(a):
        a.fill(12.)
        a.resize((2, 2, 1))
        np.add.at(a, [0, 0], 2.)
        return a.shape, np.asarray(a)

    expected_shape, expected = mutate(design.T @ design)
    shape, got = mutate(gram(design))
    assert expected_shape == shape
    np.testing.assert_array_equal(got, expected)
