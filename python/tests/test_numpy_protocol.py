"""A design in numpy and SciPy code: the results are those of the dense matrix."""

import numpy as np
import pytest
import scipy.sparse.linalg as sla

import XtX
from XtX._numpy import MatrixProtocol

N = 30
RNG = np.random.default_rng(1)
X1, X2 = RNG.normal(size=N), RNG.normal(size=N)
CODES = np.arange(N) % 3


def blocks(x):
    return XtX.from_blocks([
        dict(names=["1"]),
        dict(names=["x"], values=[x]),
        dict(names=["b", "c"], positions=[1, 2], codes=CODES),
        dict(names=["x:b", "x:c"], positions=[1, 2], codes=CODES, values=[x]),
    ], n=N)


D = blocks(X1)
OBJECTS = {
    "design": D,
    "dense": XtX.design_matrix(np.asarray(D)),
    "scaled": np.arange(1.0, N + 1) * D,
    "columns": D[:, [3, 1, 1]],
    "combination": D - blocks(X2),
}
OBJECTS |= {f"{k}.T": v.T for k, v in OBJECTS.items()}


@pytest.fixture(params=OBJECTS)
def pair(request):
    x = OBJECTS[request.param]
    return x, np.array(np.asarray(x))


@pytest.fixture
def no_dense(monkeypatch):
    """Fail when a design is converted to its dense matrix."""
    def fail(*args, **kwargs):
        raise AssertionError("formed the dense matrix")

    for cls in {c for x in OBJECTS.values() for c in type(x).__mro__ if "__array__" in vars(c) and c is not object}:
        monkeypatch.setattr(cls, "__array__", fail)


def same(a, b):
    assert np.shape(a) == np.shape(b)
    np.testing.assert_allclose(a, b, atol=1e-10)


def test_attributes(pair, no_dense):
    x, X = pair
    assert (x.ndim, x.dtype, x.size, x.shape, len(x)) == (X.ndim, X.dtype, X.size, X.shape, len(X))
    assert (np.ndim(x), np.size(x), np.shape(x)) == (X.ndim, X.size, X.shape)


def test_fast_products(pair, no_dense):
    x, X = pair
    n, p = X.shape
    b, y, B, Y = np.arange(p), np.arange(n), np.ones((p, 2)), np.ones((n, 2))
    for f in (np.dot, lambda a, c: a @ c):
        same(f(x, b), X @ b)
        same(f(x, B), X @ B)
        same(f(y, x), y @ X)
        same(f(Y.T, x), Y.T @ X)
        if n == N:  # (X'X; the n x n product of a transpose needs the dense matrix)
            same(f(x.T, x), X.T @ X)
    same(x.dot(b), X @ b)
    same(x.matvec(b), X @ b)
    same(x.rmatvec(y), X.T @ y)


@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize("kwargs", [{}, {"axis": 0}, {"axis": 1}, {"axis": -1}, {"axis": 0, "keepdims": True},
                                    {"axis": -1, "keepdims": True}, {"keepdims": True}])
def test_fast_reductions(pair, no_dense, name, kwargs):
    x, X = pair
    same(getattr(np, name)(x, **kwargs), getattr(np, name)(X, **kwargs))


def test_dense_fallback(pair):
    x, X = pair
    n, p = X.shape
    same(np.sum(x, axis=(0, 1)), X.sum())
    same(np.sum(x, axis=0, where=X > 0), X.sum(axis=0, where=X > 0))
    same(np.sum(x, axis=0, out=np.empty(p)), X.sum(axis=0))
    assert np.sum(x, axis=0, dtype=np.float32).dtype == np.float32
    same(np.dot(x, 2), X * 2)
    same(np.dot(x, np.full(p, 1j)), X @ np.full(p, 1j))
    same(np.dot(x, np.ones((2, p, 3))), np.dot(X, np.ones((2, p, 3))))
    same(np.dot(x, np.ones(p), out=np.empty(n)), X.sum(axis=1))
    same(np.hstack([x, X]), np.hstack([X, X]))
    same(np.concatenate((x, x)), np.concatenate((X, X)))
    same(np.std(x, axis=0), X.std(axis=0))
    same(np.linalg.norm(x), np.linalg.norm(X))
    same(np.linalg.lstsq(x, np.ones(n), rcond=None)[0], np.linalg.lstsq(X, np.ones(n), rcond=None)[0])
    with pytest.raises(ValueError):
        np.sum(x, axis=2)


def test_empty():
    x = D[:0]
    assert np.sum(x) == 0
    same(np.sum(x, axis=0), np.zeros(D.p))
    assert np.ndim(x) == 2 and x.size == 0


def test_scipy_operator(no_dense):
    y = RNG.normal(size=N)
    op = sla.aslinearoperator(D)
    assert op.shape == D.shape and op.dtype == np.float64
    beta = sla.lsqr(D, y, atol=1e-13, btol=1e-13)[0]
    same(D.T @ (y - D @ beta), np.zeros(D.p))


def test_comparison(pair):
    x, _ = pair
    for other in (0, x, None, np.zeros(x.shape)):
        with pytest.raises(TypeError, match="entry by entry"):
            x == other
        with pytest.raises(TypeError, match="entry by entry"):
            x != other
    assert x in [x] and {x: 1}[x] == 1


@pytest.mark.parametrize("name", [k for k in OBJECTS if not k.endswith(".T")])
def test_column_of_weights(name):
    x, w = OBJECTS[name], np.arange(1.0, N + 1)
    X, W = np.asarray(x), w[:, None]
    for got, want in [(W * x, W * X), (x * W, W * X), (x / W, X / W), (x.T @ (W * x), X.T @ (W * X))]:
        same(got, want)
    for bad in (np.ones((1, N)), np.ones((N, 2)), np.ones((N - 1, 1))):
        with pytest.raises(ValueError, match="scaled"):
            x * bad


@pytest.mark.parametrize("name", [k for k in OBJECTS if k.endswith(".T")])
def test_transpose(name):
    x, w = OBJECTS[name], np.arange(1.0, N + 1)
    X, p = np.asarray(x), x.shape[0]
    for key in (slice(1, 3), [0, 2], np.arange(p) > 0, (slice(None), slice(4)), (slice(1, 3), [0, 5]),
                (Ellipsis, slice(4)), Ellipsis):
        same(x[key], X[key])
    same(x[1], X[[1]])
    same(x[1, 2], X[1:2, 2:3])
    for got, want in [(w * x, w * X), (x * w[None, :], X * w), (x / w, X / w), (2 * x, 2 * X), (x / 2, X / 2),
                      (-x, -X), (x.T, X.T), (np.float64(2) * x, 2 * X)]:
        assert isinstance(got, MatrixProtocol)
        same(got, want)
    for axis in (0, 1, -1):
        same(x.sum(axis=axis), X.sum(axis=axis))
        same(x.mean(axis=axis), X.mean(axis=axis))
    assert len(list(x)) == p
    with pytest.raises(ValueError, match="scaled"):
        np.ones((p, 1)) * x


def test_transpose_scale_of_a_square_design():
    # (a column of p values scales the rows of the transpose: not a scale of the design's rows)
    sq = XtX.design_matrix(np.eye(3))
    with pytest.raises(ValueError, match="scaled"):
        sq.T * np.ones((3, 1))
    same(sq.T * np.arange(3.0), np.eye(3) * np.arange(3.0))
