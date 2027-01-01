"""Public preparation uses the same ordinary function on all three inputs."""

import numpy as np
import pytest

import XtX


def objective(X, b, y, w):
    e = X @ b - y
    return dict(loss=np.sum(w * e * e / 2), score=X.T @ (w * e), gram=X.T @ (w[:, None] * X))


def finish(score):
    return dict(meat=score.T @ score)


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def test_prepare_public_snapshot():
    assert {"design_compile", "design_own", "design_prepare"} <= set(XtX.__all__)
    M, y = np.eye(2), np.array([1., 3.])
    b, w = np.zeros(2), np.ones(2)
    expected = objective(M, b, y, w)
    step = XtX.design_prepare(objective, M, fixed={"y": y}, rows="w")
    M[:] = y[:] = 0
    got = step(b=b, w=w)
    assert list(got) == list(expected)
    for name in expected:
        np.testing.assert_array_equal(got[name], expected[name])
    with pytest.raises(ValueError, match="dynamic input"):
        step(b=b, outputs="loss")
    with pytest.raises(ValueError, match="source-defined"):
        XtX.design_compile("objective")


@pytest.mark.parametrize("remote", [False, True])
def test_compile_public_rebind(remote):
    M = np.column_stack((np.ones(4), [-1., 0., 1., 2.]))
    y, w = np.array([2., 4., 3., 1.]), np.arange(1., 5.)
    b, group = np.array([1., -.5]), np.array([2, 1, 2, 1])
    plan = XtX.design_compile(objective, fixed="y", rows="w")
    expected = objective(M, b, y, w)
    assert plan.bind(M, fixed={"y": y})(b=b, w=w, outputs="loss") == {"loss": expected["loss"]}
    con = None
    try:
        if remote:
            model_matrix = pytest.importorskip("formulaic").model_matrix
            con = pytest.importorskip("duckdb").connect(config={"threads": 1})
            con.execute("CREATE TABLE observations(x DOUBLE, y DOUBLE, w DOUBLE, id INTEGER)")
            con.executemany("INSERT INTO observations VALUES (?, ?, ?, ?)",
                            np.column_stack((M[:, 1], y, w, group)).tolist())
            X = model_matrix("~ x", con.table("observations"), materializer=XtX.FormulaicMaterializer)
            response, weight, key = "y", "w", "id"
        else:
            X = XtX.from_blocks([dict(names=["one"]), dict(names=["x"], values=[M[:, 1]])], n=len(M))
            response, weight, key = y, w, group
        step = plan.bind(X, fixed={"y": response})
        got = step(w=weight, b=b, outputs=["gram", "score"])
        assert list(got) == ["gram", "score"]
        for name in got:
            np.testing.assert_array_equal(got[name], expected[name])
        rows = M * (w * (M @ b - y))[:, None]
        want = np.stack([rows[group == k].sum(axis=0) for k in (1, 2)])
        grouped = plan.bind(X, fixed={"y": response}, by=key)
        scores = grouped(b=b, w=weight, outputs="score")
        np.testing.assert_array_equal(scores["keys"], [1, 2])
        np.testing.assert_array_equal(scores["score"], want)
        clustered = plan.bind(X, fixed={"y": response}, by=key, then=finish)
        np.testing.assert_array_equal(clustered(b=b, w=weight)["meat"], finish(want)["meat"])
    finally:
        if con is not None:
            con.close()


def duplicate(X, u):
    return dict(a=X.T @ u, b=X.T @ u, total=np.sum(u))


def duplicate_finish(a, b):
    return dict(left=a.T @ b, right=a.T @ b)


def test_shared_reductions_have_independent_results():
    plan = XtX.design_compile(duplicate, rows="u", coefficients=None)
    assert len(plan.program.results) == 2
    X, u = np.ones((4, 1)), np.arange(1., 5.)
    result = plan.bind(X)(u=u, outputs=("b", "total", "a"))
    assert list(result) == ["b", "total", "a"]
    result["b"][0] = -1
    np.testing.assert_array_equal(result["a"], [10])
    group = np.array([1, 1, 2, 2])
    grouped = plan.bind(X, by=group)(u=u)
    np.testing.assert_array_equal(grouped["keys"], [1, 2])
    np.testing.assert_array_equal(grouped["b"], [[3], [7]])
    assert not np.shares_memory(grouped["a"], grouped["b"])
    both = plan.bind(X, by=group, then=duplicate_finish)(u=u)
    np.testing.assert_array_equal(both["left"], [[58]])
    np.testing.assert_array_equal(both["right"], [[58]])
    assert not np.shares_memory(both["left"], both["right"])
