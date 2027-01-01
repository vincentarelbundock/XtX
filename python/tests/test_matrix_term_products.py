"""An unscaled numerical matrix term must retain its formula metadata and dense algebra."""

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def matrix_term(Z):
    frame = pd.DataFrame({"marker": np.arange(len(Z))}, index=pd.RangeIndex(8, 8 + 2 * len(Z), 2))
    return model_matrix("~ 0 + Z", frame, context={"Z": Z}, materializer=XtX.FormulaicMaterializer)


def products(X, w, u):
    return dict(gram=X.T @ (w[:, None] * X), score=X.T @ u)


def check_products(X, w, u, gram, score, *, exact=False):
    step = XtX.design_prepare(products, X, coefficients=None, rows=("w", "u"))
    expected = dict(gram=gram, score=score)
    for names in (None, ("score", "gram"), ("gram",), ("score",)):
        result = products(X, w, u) if names is None else step(w=w, u=u, outputs=names)
        assert tuple(result) == (names or tuple(expected))
        for key, value in result.items():
            assert value.shape == expected[key].shape
            if key == "gram":
                np.testing.assert_array_equal(value, value.T)
            if exact:
                np.testing.assert_array_equal(value, expected[key])
            else:
                np.testing.assert_allclose(value, expected[key], rtol=2e-12, atol=2e-10)
    return step


@pytest.mark.parametrize("p", [1, 35])
def test_matrix_term_and_array_products(p):
    rng = np.random.default_rng(921)
    Z = np.asfortranarray(rng.normal(size=(4099, p)))
    w, u = rng.normal(size=(2, 2 * len(Z)))[:, ::2]
    w[::13] = 0
    gram, score = Z.T @ (w[:, None] * Z), Z.T @ u
    for X in (matrix_term(Z), XtX.from_array(Z)):
        assert X.shape == Z.shape
        np.testing.assert_array_equal(np.asarray(X).view(np.uint64), Z.view(np.uint64))
        check_products(X, w, u, gram, score)


def test_matrix_term_owns_values_and_retains_row_metadata():
    Z = np.asfortranarray(np.arange(24.).reshape(6, 4))
    Z[0, 0] = -0.
    original = Z.copy()
    X = matrix_term(Z)
    frame = pd.DataFrame({"marker": np.arange(len(Z))}, index=X.index)
    expected = model_matrix("~ 0 + Z", frame, context={"Z": Z})
    assert X.columns == list(expected.columns) == list(X.model_spec.column_names)
    rows = np.array([5, 0, 1, 5])
    part = X[rows]
    Z[:] = -99.
    np.testing.assert_array_equal(np.asarray(X).view(np.uint64), original.view(np.uint64))
    np.testing.assert_array_equal(part.index, 8 + 2 * rows)
    np.testing.assert_array_equal(part.column("marker"), rows)
    M = original[rows]
    w, u = np.array([1., -2., 0., 3.]), np.array([0., 1., -4., 1.])
    check_products(part, w, u, M.T @ (w[:, None] * M), M.T @ u, exact=True)


def test_signed_cancellation_and_range_retry():
    # The large diagonal terms cancel. Scaling the small column first
    # underflows, although each contribution to the cross term is 2**-900.
    Z = np.asfortranarray([[2.**240, 2.**-240], [-2.**240, 2.**-240]])
    w = np.array([2.**-900, -2.**-900])
    u = np.array([2.**-650, -2.**-650])
    gram = np.array([[0., 2.**-899], [2.**-899, 0.]])
    score = np.array([2.**-409, 0.])
    for X in (matrix_term(Z), XtX.from_array(Z)):
        step = check_products(X, w, u, gram, score, exact=True)
        # A failing Gram must leave a separately requested score usable.
        bad = np.full(2, 2.**900)
        with pytest.raises(ValueError, match="non-finite|range"):
            step(w=bad, u=u)
        np.testing.assert_array_equal(step(w=bad, u=u, outputs="score")["score"], score)


def test_matrix_term_rejects_unsupported_prepared_range():
    Z = np.asfortranarray([[2.**720, 1.], [0., 1.]])
    for X in (matrix_term(Z), XtX.from_array(Z)):
        with pytest.raises(ValueError, match="range"):
            XtX.design_prepare(products, X, coefficients=None, rows=("w", "u"))


@pytest.mark.skipif(np.finfo(np.longdouble).maxexp <= 1024 or np.finfo(np.longdouble).nmant <= 52,
                    reason="The repair needs extended exponent and mantissa ranges.")
def test_underflowed_diagonal_does_not_mask_cancellation():
    a = 2.**-27
    Z = np.asfortranarray([[2.**-240 * (1-a), 2.**240 * (1+a)], [2.**-240, -2.**240]])
    w = np.full(2, 2.**-596)
    for A in (matrix_term(Z), XtX.from_array(Z)):
        step = XtX.design_prepare(products, A, coefficients=None, rows=("w", "u"))
        for gram in ((A.T @ (w[:, None] * A)), step(w=w, u=w)["gram"]):
            assert gram[0, 0] == 0.
            assert gram[0, 1] == gram[1, 0] == -2.**-650
    # Four individually unrepresentable contributions sum to DBL_TRUE_MIN.
    tiny = np.full((4, 1), 2.**-240)
    weights = np.full(4, 2.**-596)
    for A in (matrix_term(tiny), XtX.from_array(tiny)):
        check_products(A, weights, np.zeros(4), np.array([[2.**-1074]]), np.zeros(1), exact=True)


@pytest.mark.parametrize("threads", [1, 4])
def test_rectangular_product_replays_cancellation_and_checks_last_column(threads):
    XtX.options(threads=threads)
    n = 8193
    Z = np.ones((n, 13), order="F")
    Z[:, -1] = 0
    Y = np.zeros((n, 3), order="F")
    Y[:3, 0] = [1e20, 1., -1e20]
    Y[-1, 1] = 3.
    expected = np.tile([1., 3., 0.], (13, 1))
    expected[-1] = 0
    for X in (matrix_term(Z), XtX.from_array(Z)):
        np.testing.assert_array_equal(X.T @ Y, expected)
        Y[-1, -1] = np.nan
        assert np.isnan((X.T @ Y)[:, -1]).all()
        Y[-1, -1] = 0.


def scores(X, u, v):
    return dict(s=X.T @ u, t=X.T @ v)


@pytest.mark.parametrize("threads", [1, 4])
def test_dense_score_keeps_low_bits_when_a_sibling_retries(threads):
    XtX.options(threads=threads)
    n = 131075
    Z = np.ones((n, 2), order="F")
    Z[[0, -1], 1] += 2.**-27
    u, v = np.zeros((2, n))
    u[[0, 1, -1]] = [1e40, 1., -1e40]
    v[[0, 4, -1]] = [2.**26, 2.**-30, -2.**26]
    for X in (matrix_term(Z), XtX.from_array(Z)):
        step = XtX.design_prepare(scores, X, coefficients=None, rows=("u", "v"))
        both = step(u=u, v=v)
        for name, expected in (("s", 1.), ("t", 2.**-30)):
            np.testing.assert_array_equal(both[name], np.full(2, expected))
            np.testing.assert_array_equal(step(u=u, v=v, outputs=name)[name], both[name])
        np.testing.assert_array_equal(X.T @ u, both["s"])
        np.testing.assert_array_equal(X.T @ v, both["t"])
        if np.finfo(np.longdouble).nmant > 52:
            w = np.zeros(n)
            w[:2] = [1 - 2.**-27, -1.]
            np.testing.assert_array_equal(X.T @ w, [-2.**-27, -2.**-54])


@pytest.mark.parametrize("threads", [1, 4])
def test_matrix_term_predictions(threads):
    XtX.options(threads=threads)
    rng = np.random.default_rng(731)
    Z = rng.normal(size=(8193, 9))
    X = matrix_term(Z)
    for k in (2, 8):
        B = rng.normal(size=(Z.shape[1], k))
        np.testing.assert_allclose(X @ B, Z @ B, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("threads", [1, 4])
def test_grouped_dense_scores_keep_group_order_and_compensation(threads):
    XtX.options(threads=threads)
    n = 65538
    by = np.arange(n) % 3
    u = np.zeros(n)
    u[:3], u[3:6], u[-3:] = 1e20, [1., -3., 2.], -1e20
    z = np.tile([1., 2., -1., 4.], (n, 1))
    expected = np.outer([1., -3., 2.], z[0])
    plan = XtX.design_compile(scores, coefficients=None, rows=("u", "v"))
    for X in (matrix_term(z), XtX.from_array(z)):
        step = plan.bind(dict(X=X), by=by)
        direct = XtX.design_statistic(X, "sum", by=by, weights=u)
        np.testing.assert_array_equal(direct.values, expected)
        np.testing.assert_array_equal(step(u=u, v=-u)["s"], expected)
        np.testing.assert_array_equal(step(u=u, v=-u, outputs="s")["s"], expected)
        np.testing.assert_array_equal(X.T @ u, expected.sum(axis=0))
