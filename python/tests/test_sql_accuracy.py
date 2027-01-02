"""Prepared DuckDB reductions keep finite residuals and reject live invalid arithmetic (#43)."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import XtX
from _frames import design_matrix, duckdb


@pytest.fixture(params=[1, 4])
def con(request):
    old = XtX.options(threads=request.param)
    try:
        with duckdb.connect() as db:
            db.execute(f"SET threads = {request.param}")
            yield db
    finally:
        XtX.options(**old)


def test_grouped_cancellation_and_selection(con):
    def moments(X, y):
        return dict(score=X.T @ y, total=np.sum(y), gram=X.T @ (y[:, None] * X))

    def finish(score, total):
        return dict(meat=score.T @ score, mixed=total.T @ score)

    # The last group has two ordinary observations, with score (5, 1).
    con.register("obs", pd.DataFrame(dict(
        g=[1, 1, 1, 2, 2, 2, 3, 3],
        x=[1., 1., 1., -2., -2., -2., 2., -1.],
        y=[1e16, 1., -1e16, 1e20, 1., -1e20, 2., 3.])))
    X = design_matrix("~ x", con, table="obs")
    plan = XtX.design_compile(moments, coefficients=None, fixed="y")
    grouped = plan.bind(X, fixed={"y": "y"}, by="g")
    expected = dict(score=[[1., 1.], [1., -2.], [5., 1.]], total=[1., 1., 5.],
                    gram=[[[1., 1.], [1., 1.]], [[1., -2.], [-2., 4.]], [[5., 1.], [1., 11.]]])
    for names in (("score",), ("gram", "total", "score")):
        out = grouped(outputs=names)
        assert tuple(out) == ("keys", *names)
        np.testing.assert_array_equal(out["keys"], [1, 2, 3])
        for name in names:
            np.testing.assert_array_equal(out[name], expected[name])

    outer = plan.bind(X, fixed={"y": "y"}, by="g", then=finish)
    for names in (("meat",), ("mixed", "meat")):
        out = outer(outputs=names)
        assert tuple(out) == names
        np.testing.assert_array_equal(out["meat"], [[27., 4.], [4., 6.]])
        if "mixed" in names:
            np.testing.assert_array_equal(out["mixed"], [[27., 4.]])


def test_outer_cancellation_across_singleton_groups(con):
    def scores(X, y):
        return dict(score=X.T @ y, weight=X.T @ (y * 0 + 1))

    def finish(score, weight):
        return dict(mixed=weight.T @ score)

    con.register("obs", pd.DataFrame(dict(x=[1., 1., 1.], g=[1, 2, 3], y=[1e20, 1., -1e20])))
    X = design_matrix("~ 0 + x", con, table="obs")
    step = XtX.design_prepare(scores, X, fixed={"y": "y"}, coefficients=None, by="g", then=finish)
    np.testing.assert_array_equal(step()["mixed"], [[1.]])


def test_signed_multiplication_residual(con):
    def moments(X, y):
        return dict(score=X.T @ y, gram=X.T @ (y[:, None] * X))

    # (1 - h) * (1 + h) - 1 = -h**2. Rounding the first product loses it.
    h = 2.**-27
    con.register("obs", pd.DataFrame(dict(x=[1 - h, 1.], y=[1 + h, -1.])))
    X = design_matrix("~ x", con, table="obs")
    step = XtX.design_prepare(moments, X, fixed={"y": "y"}, coefficients=None)
    out = step()
    np.testing.assert_array_equal(out["score"], [h, -h*h])
    assert out["gram"][0, 1] == out["gram"][1, 0] == -h*h


def test_outer_product_residual(con):
    def moments(X, y):
        return dict(score=X.T @ y, plain=X.T @ (y * 0 + 1))

    def finish(score, plain):
        return dict(mixed=plain.T @ score)

    h = 2.**-27
    con.register("obs", pd.DataFrame(dict(x=[1 - h, 1.], y=[1 + h, -1.], g=[1, 2])))
    X = design_matrix("~ x", con, table="obs")
    step = XtX.design_prepare(moments, X, fixed={"y": "y"}, coefficients=None, by="g", then=finish)
    assert step()["mixed"][1, 0] == -h*h


def test_bounded_result_cannot_mask_live_overflow(con):
    def scores(X, y):
        return dict(safe=X.T @ expit(y), masked=X.T @ expit(2 * y))

    def finish(safe, masked):
        return dict(good=safe.T @ safe, bad=safe.T @ masked)

    con.register("obs", pd.DataFrame(dict(x=[1., 1.], g=[1, 2], y=[np.finfo(float).max, 0.])))
    X = design_matrix("~ 0 + x", con, table="obs")
    plan = XtX.design_compile(scores, coefficients=None, fixed="y")
    grouped = plan.bind(X, fixed={"y": "y"}, by="g")
    outer = plan.bind(X, fixed={"y": "y"}, by="g", then=finish)
    np.testing.assert_array_equal(grouped(outputs="safe")["safe"], [[1.], [.5]])
    np.testing.assert_array_equal(outer(outputs="good")["good"], [[1.25]])
    for step, name in ((grouped, "masked"), (outer, "bad")):
        for outputs in (name, None):
            with pytest.raises((ValueError, duckdb.Error), match="(?i)non-finite"):
                step(outputs=outputs)
