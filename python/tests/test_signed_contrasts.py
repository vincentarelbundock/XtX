"""Signed level tables must preserve support, signs and the original contributions."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

import XtX
from _sums import EXACT, LEVEL, NUMERIC, assert_diagonal, assert_sums


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def _signed(g, x, table):
    names = [f"c{i}" for i in range(table.shape[1])]
    return XtX.from_blocks([
        dict(names=["one"]), dict(names=["x"], values=[x]),
        dict(names=names, codes=g, encoding=table),
        dict(names=["x:" + k for k in names], codes=g, values=[x], encoding=table),
    ], n=len(x))


def _treatment(g):
    return XtX.from_blocks([dict(names=[f"f{i}" for i in range(1, g.G)],
                                 codes=g, positions=range(1, g.G))], n=g.n)


def _products(X, Z, b, u, w):
    eta = X @ b
    return dict(total=np.sum(eta), score=X.T @ (eta + u), gram=X.T @ (w[:, None] * X),
                mixed=X.T @ (w[:, None] * Z), reverse=Z.T @ (w[:, None] * X))


def _reference(fun, A, B, args, key, labels):
    if key is None:
        return fun(A, B, *args)
    parts = []
    for level in labels:
        take = key == level
        parts.append(fun(A[take], B[take], *(a[take] for a in args)))
    return {k: np.stack([r[k] for r in parts]) for k in parts[0]}


@pytest.mark.parametrize("table", [
    np.vstack((np.eye(6), -np.ones(6))),
    np.eye(7) - np.roll(np.eye(7), 1, axis=1),
    np.array([[1., 1, 0, 0], [1, -1, 1, 0], [0, 1, 1, -1], [-1, 0, -1, 1],
              [0, 0, 0, 0], [-1, -1, 1, -1], [1, 0, -1, 0]]),
], ids=["sum", "cyclic", "overlap"])
def test_signed_prediction_and_rectangular_products(table):
    # Small integers make every intermediate of the dense reference exact.
    i = np.arange(2077)
    f, h, key = (i + i // 9) % 7, (3 * i + i // 11) % 7, (i // 13) % 4
    x, u, w = i % 9 - 4., i % 5 - 2., i % 11 - 5.
    g = XtX.design_groups(x[:, None], f)
    shuffled = XtX.design_groups(x[:, None], key, levels={"id": [2, 4, 0, 1, 3]})
    X = _signed(g, x, table)
    A = np.column_stack((np.ones(len(i)), x, table[f], x[:, None] * table[f]))
    b = np.arange(X.p, dtype=float) - 6
    assert_array_equal(np.asarray(X), A)
    assert_array_equal(X @ b, A @ b)
    main, slope = X._structure.schema.blocks[-2:]
    factor = main.inputs[-1][0]
    assert factor is slope.inputs[-1][0]
    membership = X._structure.buffers[factor.var].array
    assert np.shares_memory(membership, g.codes)

    def reference(a, z, v, weight):
        return _products(a, z, b, v, weight)

    plan = XtX.design_compile(_products, designs=("X", "Z"), rows=("u", "w"))
    for partition, codes in [(g, f), (XtX.design_groups(x[:, None], h), h)]:
        Z = _treatment(partition)
        B = np.eye(7)[codes, 1:]
        assert_array_equal(np.asarray(Z), B)
        assert np.shares_memory(membership, Z._structure.buffers[0].array) == (partition is g)
        # Rebind the same program across shared and independent memberships.
        for by, group, labels in [(None, None, None), (g, f, range(7)), (shuffled, key, [2, 4, 0, 1, 3])]:
            step = plan.bind({"X": X, "Z": Z}, by=by)
            result = step(b=b, u=u, w=w)
            ref = _reference(reference, A, B, (u, w), group, labels)
            if by is not None:
                assert_array_equal(result["keys"], labels)
            for k, expected in ref.items():
                assert_array_equal(result[k], expected)
            assert_array_equal(step(b=b, u=u, w=w, outputs="score")["score"], ref["score"])
            assert_array_equal(X.crossprod(w[:, None] * X, by=by), ref["gram"])
            assert_array_equal(X.crossprod(w[:, None] * Z, by=by), ref["mixed"])


def _weighted(X, Z, w):
    return dict(score=X.T @ w, gram=X.T @ (w[:, None] * X), mixed=X.T @ (w[:, None] * Z))


def test_signed_cancellation_by_class_of_cell():
    # The first two levels visited cancel products larger than binary64.
    # The next leaves a product residual and the last a subnormal.
    big, scale, d = 2.**900, 2.**100, 2.**-27
    f = np.array([3, 0, 3, 0, 3, 0, 2, 2, 1])
    x = np.array([scale, scale, 1., 1., scale, scale, 1 + d, 1., 1.])
    w = np.array([big, -big, 1., -1., -big, big, 1 - d, -1., 2.**-1074])
    g = XtX.design_groups(x[:, None], f)
    table = np.vstack((np.eye(3), -np.ones(3)))
    X, Z = _signed(g, x, table), _treatment(g)
    A, B = np.asarray(X), np.asarray(Z)
    numeric = np.array([0, 1, 0, 0, 0, 1, 1, 1])
    of_numeric = np.array([EXACT, LEVEL, NUMERIC])
    classes = dict(score=np.array([EXACT, NUMERIC])[numeric], gram=of_numeric[np.add.outer(numeric, numeric)],
                   mixed=of_numeric[numeric][:, None])
    plan = XtX.design_compile(_weighted, designs=("X", "Z"), coefficients=None, rows="w")
    for by in (None, g):
        prepared = plan.bind({"X": X, "Z": Z}, by=by)(w=w)
        ordinary = _weighted(X, Z, w) if by is None else dict(
            score=XtX.design_statistic(X, "sum", by=g, weights=w).values,
            gram=X.crossprod(w[:, None] * X, by=g), mixed=X.crossprod(w[:, None] * Z, by=g))
        for result in (ordinary, prepared):
            for k, other in dict(score=(w,), gram=(A, w), mixed=(B, w)).items():
                for i, got in enumerate([result[k]] if by is None else result[k]):
                    rows = slice(None) if by is None else f == i
                    assert_sums(got, A[rows], *(a[rows] for a in other), c=classes[k])


def test_diagonal_squares_signed_support_and_reaches_zeros():
    x = np.array([1., 1., 1., 2., 3.])
    table = np.array([[1., 0.], [0., 1.], [-1., -1.]])
    d = _signed(np.array([2, 2, 2, 0, 1]), x, table)
    w = np.array([2.**60, 1., -2.**60, 2., -1.])
    a = np.asarray(d)
    got = XtX.gram_diagonal(d, weights=w)
    assert_array_equal(got[[0, 2, 3]], [2., 3., 0.])
    assert_diagonal(got, a, w)
    for bad in (np.inf, np.nan):
        w = np.array([1., 1., 1., bad, 1.])
        with np.errstate(invalid="ignore"):
            assert_array_equal(XtX.gram_diagonal(d, weights=w), (a * (w[:, None]*a)).sum(axis=0))
