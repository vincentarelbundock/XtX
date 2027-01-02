"""Products against a column of ones have an exact integer reference."""

from fractions import Fraction

import numpy as np
import pytest

import XtX
from _sums import EXACT, LEVEL, NUMERIC, assert_rows, assert_sums


def products(X, Z, u):
    return dict(g=X.T @ u, xz=X.T @ (u[:, None] * Z), zx=Z.T @ (u[:, None] * X))


@pytest.mark.parametrize("n", [6, 131072])
@pytest.mark.parametrize("threads", [1, 4])
def test_mixed_accumulation(n, threads):
    pd = pytest.importorskip("pandas")
    model_matrix = pytest.importorskip("formulaic").model_matrix
    previous = XtX.options(threads=threads)
    try:
        by = np.repeat([1, 2], n // 2)
        X = model_matrix("~ 0 + f", pd.DataFrame(dict(f=pd.Categorical(by))),
                         materializer=XtX.FormulaicMaterializer)
        plan = XtX.design_compile(products, designs=("X", "Z"), rows="u", coefficients=None)
        data = dict(X=X, Z=np.ones((n, 1)))
        step, grouped = plan.bind(data), plan.bind(data, by=by)
        def weighted(X, u):
            return dict(g=X.T @ u, H=X.T @ (u[:, None] * X))

        pair = XtX.design_prepare(weighted, X, coefficients=None, rows="u")
        for large in (1e16, 1e20):
            u = np.zeros(n)
            u[[0, 1, n // 2 - 1, n - 1]] = [large, 1, -large, -3]
            np.testing.assert_array_equal(X.T @ u, [1, -3])
            if n == 6:
                scales = np.r_[np.ones(128), -1.]
                np.testing.assert_array_equal(X.T @ np.outer(u, scales), np.outer([1, -3], scales))
            np.testing.assert_array_equal(X.T @ (u[:, None] * X), np.diag([1, -3]))
            result = pair(u=u)
            np.testing.assert_array_equal(result["g"], [1, -3])
            np.testing.assert_array_equal(result["H"], np.diag([1, -3]))
            for names in (["g"], ["xz"], ["zx"], ["g", "xz", "zx"], ["zx", "g", "xz"]):
                got = step(u=u, outputs=names)
                assert list(got) == names
                for key in names:
                    np.testing.assert_array_equal(got[key].ravel(), [1, -3])
            direct = XtX.design_statistic(X, "sum", by=by, weights=u)
            np.testing.assert_array_equal(direct.values, np.diag([1, -3]))
            result = grouped(u=u)
            for key in ("g", "xz", "zx"):
                np.testing.assert_array_equal(result[key].ravel(), [1, 0, 0, -3])
    finally:
        XtX.options(**previous)


@pytest.mark.parametrize("threads", [1, 4])
def test_dense_moments_selection(threads):
    def moments(X, w):
        return dict(total=np.sum(w), score=X.T @ w, gram=X.T @ (w[:, None] * X), plain=X.T @ X)

    previous = XtX.options(threads=threads)
    try:
        def check(x, w, cancels=False):
            X = np.column_stack((np.ones(len(x)), x))
            step = XtX.design_prepare(moments, X, coefficients=None, rows="w")
            out = step(w=w)
            if cancels:
                assert out["total"] == float(sum(map(Fraction, w.tolist())))
                assert_sums(out["score"], X, w)
                assert_sums(out["gram"], X, X, w)
                assert_sums(out["plain"], X, X)
            else:
                for key, ref in moments(X, w).items():
                    np.testing.assert_allclose(out[key], ref, atol=1e-10, rtol=1e-10)
            np.testing.assert_array_equal(out["gram"], out["gram"].T)
            for key in out:
                np.testing.assert_array_equal(step(w=w, outputs=key)[key], out[key])

        check(np.ones(3), np.array([1e20, 1., -1e20]), cancels=True)
        h = 2.**-27
        check([1 - h, 1.], np.array([1 + h, -1.]), cancels=True)
        i = np.arange(32779)
        check(np.sin(i / 37), np.cos(i / 29) - 0.1)
    finally:
        XtX.options(**previous)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("n", [4, 131072])
def test_opposite_products_by_class_of_cell(threads, n):
    pd = pytest.importorskip("pandas")
    model_matrix = pytest.importorskip("formulaic").model_matrix
    previous = XtX.options(threads=threads)
    try:
        def moments(X, w):
            return dict(score=X.T @ w, gram=X.T @ (w[:, None] * X), total=np.sum(w))

        x = np.ones(n)
        x[[0, -2]] += 2.**-27
        d = pd.DataFrame(dict(x=x, f=pd.Categorical(["a"] * (n - 1) + ["b"])))
        X = model_matrix("~ 0 + f + x", d, materializer=XtX.FormulaicMaterializer)
        A = np.asarray(X)
        by_class = [EXACT, EXACT, NUMERIC]
        step = XtX.design_prepare(moments, X, coefficients=None, rows="w")

        def check(w):
            out = step(w=w)
            assert_sums(out["score"], A, w, c=by_class)
            assert_sums(out["total"], np.ones(n), w, c=EXACT)
            assert_sums(out["gram"][0], A[:, 0], A, w, c=[EXACT, EXACT, LEVEL])
            for key in ("score", "gram"):
                np.testing.assert_array_equal(out[key], step(w=w, outputs=key)[key])

        w = np.zeros(n)
        w[[0, 1, -2]] = [1e40, 1., -1e40]
        check(w)
        if n > 4:
            # Only the first worker sees a subnormal. Opposite products
            # straddle workers. Then test cancellation in the correction.
            w[2] = 2.**-1074
            check(w)
            w[1:4] = [1e16, 1., -1e16]
            check(w)

            # Only one worker crosses the range threshold. The level and
            # the total are exact here. The numeric column has a bound.
            w.fill(0.)
            w[[0, -2]] = np.array([1., -1.]) * (1 - 2.**-44)
            w[2] = 2.**-42
            out = step(w=w)
            assert out["score"][0] == out["total"] == 2.**-42
            check(w)

            def distinct(X, w, u):
                return dict(g=X.T @ u, H=X.T @ (w[:, None] * X))

            step = XtX.design_prepare(distinct, X, coefficients=None, rows=("w", "u"))
            u = np.zeros(n)
            u[[1, 2, -2]] = [1e40, 1., -1e40]
            w = np.zeros(n)
            h = 2.**-27
            # Both endpoints have the same x, so use an interior row for -1.
            w[[0, -3]] = [1 - h, -1.]
            out = step(w=w, u=u)
            # A cell does not depend on the other outputs, so neither does its bound.
            assert_sums(out["H"][0, 2], A[:, 0], A[:, 2], w, c=LEVEL)
            np.testing.assert_array_equal(out["H"], step(w=w, u=u, outputs="H")["H"])
            assert_sums(out["g"], A, u, c=by_class)
            # Two responses, alone and together.
            u.fill(0.)
            u[[1, 2, -3]] = [1e40, 1., -1e40]
            rhs = X.T @ np.column_stack((w, u))
            assert_sums(rhs, A, np.column_stack((w, u)), c=np.reshape(by_class, (3, 1)))
            for y in (w, u):
                assert_sums(X.T @ y, A, y, c=by_class)
    finally:
        XtX.options(**previous)


@pytest.mark.parametrize("threads", [1, 4])
def test_projection_cancels_within_its_bound(threads):
    def score(X, b):
        z = X @ b
        return dict(value=np.sum(z), positive=np.sum(1. * (0 < z)))

    old = XtX.options(threads=threads)
    try:
        n = 8195
        M = np.ones((n, 3))
        D = XtX.from_blocks([dict(names=["1"]), dict(names=["x"], values=[np.ones(n)]),
                             dict(names=["b"], positions=[1], codes=np.arange(n) % 2)], n=n)
        b = np.array([2.**60, 1., -2.**60])
        for X in (XtX.from_array(M), D):
            assert_rows(X @ b, np.asarray(X), b)
            step = XtX.design_prepare(score, X)
            assert step(b=b, outputs="positive")["positive"] == step(b=b)["positive"]
        X = XtX.from_array(M[:1])
        assert_rows([XtX.design_prepare(score, X)(b=b)["value"]], M[:1], b)
        A = XtX.from_array(np.ones((1, 4)))
        b = np.r_[b, 4096.]
        for got in (A @ b, [XtX.design_prepare(score, A)(b=b)["value"]]):
            assert_rows(got, np.ones((1, 4)), b)
        bad = XtX.from_array(np.array([[1., np.nan]]))
        np.testing.assert_array_equal(bad @ [0., 0.], [np.nan])
        top = np.finfo(float).max
        np.testing.assert_array_equal(X @ [top, top, -top], [top])
        half, tiny = np.full((1, 2), .5), np.full(2, 2.**-1074)
        assert_rows(XtX.from_array(half) @ tiny, half, tiny)
    finally:
        XtX.options(**old)


@pytest.mark.parametrize("threads", [1, 4])
def test_score_cancels_within_its_bound(threads):
    def score(X, w):
        return dict(g=X.T @ w, s=np.sum(w))

    previous = XtX.options(threads=threads)
    try:
        # The rounded leading product is one: the exact sum is below the
        # rounding of its terms. Then products that underflow, and a large
        # pair around a small term.
        d = 2.**-27
        for x, w in (([1+d, 1], [1-d, -1]), ([.5, .5], [2.**-1074]*2),
                     ([1., 1., 1.], [2.**100, 15., -2.**100])):
            v = np.asarray(w, dtype=float)
            for X in (XtX.from_array(np.array(x)[:, None]),
                      XtX.from_blocks([dict(names=["x"], values=[np.asarray(x)])], n=len(x))):
                assert_sums(X.T @ v, x, v)
                step = XtX.design_prepare(score, X, coefficients=None, rows="w")
                for outputs in ("g", ("s", "g")):
                    assert_sums(step(w=v, outputs=outputs)["g"], x, v)
    finally:
        XtX.options(**previous)


def test_mapped_weighted_gram_underflow():
    # Every weighted square rounds to zero individually. Four of them
    # sum to the smallest subnormal. Each can lose half a unit.
    x = np.full(5, 2.**-100)
    X = XtX.from_blocks([dict(names=["x"], values=[x]),
                         dict(names=["y"], values=[-x])], n=len(x))
    w = np.full(5, 2.**-876)
    w[-1] = 0.
    A = np.column_stack((x, -x))

    def gram(X, w):
        return dict(H=X.T @ (w[:, None] * X))

    step = XtX.design_prepare(gram, X, coefficients=None, rows="w")
    for H in (step(w=w)["H"], X.T @ (w[:, None] * X)):
        np.testing.assert_array_equal(H, H.T)
        assert_sums(H, A, A, w)
    np.testing.assert_array_equal(step(w=w * 0)["H"], np.zeros((2, 2)))
