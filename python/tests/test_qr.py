"""XtX.qr(): the QR factorization of a design, against numpy and scipy."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
import scipy.linalg

import XtX
from XtX import _core


def test_rank_policy_boundaries():
    dg = np.array([0., 1e-280, 1e280])
    dres, lower, _ = _core.qr_plan(dg, 3, 1e-7, 1.)
    assert lower is None and dres[0] == 0 and np.isnan(dres[1:]).all()
    assert _core.qr_plan(np.array([1e-281]), 1, 1e-7, 0.) is None
    assert _core.qr_plan(np.ones(128), 128, 1e-7, 0.)[1] is not None
    # a column whose square underflowed
    assert _core.qr_recheck(np.zeros(3), [1], np.ones(1), np.ones(1), .5) == 0
    # a tie is kept, and a zero residual never is
    assert _core.qr_recheck(np.ones(3), [1, 3], np.array([.5, 0.]), np.ones(2), .5) == 2
    assert _core.qr_recheck(np.ones(3), [2, 3], np.array([.4, 0.]), np.ones(2), .5) == 1
    assert _core.qr_recheck(np.ones(3), [2], np.zeros(1), np.ones(1), 0.) == 1


def test_refine_rejects_whole_response():
    b = np.ones((2, 2))
    db = np.array([[1., 1.], [np.inf, 1.]])
    updated, size = _core.qr_update(b, db, np.inf)
    np.testing.assert_array_equal(updated, [[1., 2.], [1., 2.]])
    assert size == .5
    assert _core.qr_update(b, db, size)[1] == 0
    with pytest.raises(ValueError):
        _core.qr_update(b, db[:, :1], size)


def _data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(dict(
        y=rng.normal(size=n),
        x1=rng.normal(size=n),
        x2=rng.normal(size=n),
        w=rng.uniform(0.5, 2.0, size=n),
        f=pd.Categorical(rng.choice(list("abcd"), n)),
        g=rng.choice(["u", "v", "w"], n),
    ))
    d["x3"] = d.x1 + d.x2
    d["x4"] = 2 * d.x1
    d["xb"] = 1e7 + 10 * rng.normal(size=n)
    return d


@pytest.fixture(scope="module")
def d():
    return _data()


def _independent(X, tol=1e-7):
    """The columns lm() keeps: each column whose residual after the columns kept
    before it has a norm of at least tol times its own."""
    keep = []
    for j in range(X.shape[1]):
        x = X[:, j]
        if keep:
            Q = np.linalg.qr(X[:, keep])[0]
            x = x - Q @ (Q.T @ x)
        if np.linalg.norm(x) >= tol * np.linalg.norm(X[:, j]) and np.linalg.norm(X[:, j]) > 0:
            keep.append(j)
    return keep


FULL = ["y ~ x1 + x2", "y ~ f * g + x1", "y ~ x1 * f + x2", "y ~ 0 + f + g:x1", "y ~ poly(x1, 3) + g"]


@pytest.mark.parametrize("formula", FULL)
def test_full_rank_against_lstsq(d, formula):
    D = design_matrix(formula, d)
    X = np.asarray(D)
    q = XtX.qr(D)
    assert q.rank == X.shape[1]
    assert list(q.pivot) == list(range(X.shape[1]))
    y = d.y.to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(q.coef(y), b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(q.fitted(y), X @ b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(q.resid(y), y - X @ b, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(q.fitted(y) + q.resid(y), y, atol=1e-12)
    # the factor and Q: those of scipy, up to the sign of each column
    Qs, Rs = scipy.linalg.qr(X, mode="economic")
    sgn = np.sign(np.diag(Rs)) * np.sign(np.diag(q.R()))
    np.testing.assert_allclose(q.R(), Rs * sgn[:, None], rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(q.Q(), Qs * sgn, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(q.qty(y), sgn * (Qs.T @ y), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(q.qy(q.qty(y)), q.fitted(y), rtol=1e-8, atol=1e-9)


def test_matrix_response(d):
    D = design_matrix("y ~ x1 + f", d)
    X = np.asarray(D)
    Y = np.column_stack([d.y, d.x2, d.x1**2])
    q = XtX.qr(D)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    assert q.coef(Y).shape == b.shape
    np.testing.assert_allclose(q.coef(Y), b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(q.fitted(Y), X @ b, rtol=1e-9, atol=1e-10)
    assert q.coef(d.y).ndim == 1


RANK_DEFICIENT = ["y ~ x1 + x2 + x3", "y ~ x1 + x3 + x2 + x4", "y ~ f + x1 + x1:f + x3 + x4", "y ~ 0 + f + g + x1 + x4"]


@pytest.mark.parametrize("formula", RANK_DEFICIENT)
@pytest.mark.parametrize("tol", [1e-7, 1e-3])
def test_rank_deficient(d, formula, tol):
    D = design_matrix(formula, d, ensure_full_rank=False)
    X = np.asarray(D)
    keep = _independent(X, tol)
    q = XtX.qr(D, tol=tol)
    assert q.rank == len(keep) < X.shape[1]
    assert list(q.pivot[: q.rank]) == keep
    assert sorted(q.pivot) == list(range(X.shape[1]))
    y = d.y.to_numpy()
    b = q.coef(y)
    assert np.all(np.isnan(np.delete(b, keep)))
    ref = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
    np.testing.assert_allclose(b[keep], ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(q.fitted(y), X[:, keep] @ ref, rtol=1e-8, atol=1e-10)
    # R: kept block triangular with the factor of the kept columns
    R = q.R()
    assert R.shape == (X.shape[1], X.shape[1])
    np.testing.assert_allclose(np.abs(np.diag(R)[: q.rank]), np.abs(np.diag(scipy.linalg.qr(X[:, keep], mode="r")[0])),
                               rtol=1e-8)
    np.testing.assert_allclose(R[: q.rank, : q.rank].T @ R[: q.rank, : q.rank], X[:, keep].T @ X[:, keep], rtol=1e-9, atol=1e-11)
    # the rank is that of scipy's pivoted QR
    Rs, P = scipy.linalg.qr(X, mode="r", pivoting=True)
    r = np.abs(np.diag(Rs[0] if isinstance(Rs, tuple) else Rs))
    assert q.rank == int(np.sum(r > 1e-7 * r[0])) or tol != 1e-7


def test_dense_matrix_and_ties():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 6))
    X[:, 4] = X[:, 0] - X[:, 2]
    X[:, 5] = 0.0
    q = XtX.qr(X)
    assert q.rank == 4
    assert list(q.pivot) == [0, 1, 2, 3, 4, 5][:4] + [4, 5]
    y = rng.normal(size=50)
    np.testing.assert_allclose(q.coef(y)[:4], np.linalg.lstsq(X[:, :4], y, rcond=None)[0], rtol=1e-10)
    assert np.all(np.isnan(q.coef(y)[4:]))
    # a column at exactly tol times its norm is kept (dqrdc2's tie)
    Z = np.eye(3)
    Z[:, 2] = [1, 0, 1e-3]
    assert XtX.qr(Z, tol=1e-3 / np.sqrt(1 + 1e-6)).rank == 3


def test_weights(d):
    D = design_matrix("y ~ x1 + f", d)
    X = np.asarray(D)
    y = d.y.to_numpy()
    w = d.w.to_numpy()
    q = XtX.qr(D * np.sqrt(w))
    sw = np.sqrt(w)
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    np.testing.assert_allclose(q.coef(y * sw), b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(q.fitted(y * sw), (X * sw[:, None]) @ b, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(q.R().T @ q.R(), (X * w[:, None]).T @ X, rtol=1e-9, atol=1e-11)


def _shifted_reference(formula, d):
    """The design of d, its design with xb - 1e7 (an exact shift of integers), and the
    integer matrix T with X(shifted) = X T, as it must be (entries 0, 1, -1e7)."""
    D = design_matrix(formula, d)
    d2 = d.copy()
    d2["xb"] = d.xb - 1e7
    X = np.asarray(D)
    Xt = np.asarray(design_matrix(formula, d2))
    Tinv = np.round(np.linalg.lstsq(Xt, X, rcond=None)[0])
    return D, X, Xt, np.round(np.linalg.inv(Tinv))


@pytest.mark.parametrize("formula", ["y ~ xb + x1", "y ~ xb * x1 + f", "y ~ xb + x1 + x3", "y ~ xb:x1 + x1 + f + xb"])
def test_ill_conditioned_centered(d, formula):
    D, X, Xt, T = _shifted_reference(formula, d)
    y = d.y.to_numpy()
    q = XtX.qr(D)
    assert q._centered is not None
    assert q.rank == X.shape[1]
    # the coefficients, and the covariance matrix from R, against the shifted design
    bt = np.linalg.lstsq(Xt, y, rcond=None)[0]
    np.testing.assert_allclose(q.coef(y), T @ bt, rtol=1e-8, atol=1e-8)
    Vt = np.linalg.inv(Xt.T @ Xt)
    V0 = T @ Vt @ T.T
    Ri = scipy.linalg.solve_triangular(q.R(), np.eye(q.rank))
    V = Ri @ Ri.T
    sd = np.sqrt(np.outer(np.diag(V0), np.diag(V0)))
    assert np.max(np.abs(V - V0) / sd) < 1e-7
    # the fitted values and residuals
    np.testing.assert_allclose(q.fitted(y), Xt @ bt, rtol=1e-9, atol=1e-9)


def test_ill_conditioned_weighted(d):
    D, X, Xt, T = _shifted_reference("y ~ xb * x1 + f", d)
    y = d.y.to_numpy()
    sw = np.sqrt(d.w.to_numpy())
    q = XtX.qr(D * sw)
    assert q._centered is not None
    bt = np.linalg.lstsq(Xt * sw[:, None], y * sw, rcond=None)[0]
    np.testing.assert_allclose(q.coef(y * sw), T @ bt, rtol=1e-8, atol=1e-8)
    Vt = np.linalg.inv((Xt * sw[:, None]).T @ (Xt * sw[:, None]))
    V0 = T @ Vt @ T.T
    Ri = scipy.linalg.solve_triangular(q.R(), np.eye(q.rank))
    sd = np.sqrt(np.outer(np.diag(V0), np.diag(V0)))
    assert np.max(np.abs(Ri @ Ri.T - V0) / sd) < 1e-7


def test_ill_conditioned_dense_matrix(d):
    # a matrix has no variables: its columns are shifted by their means
    X = np.asarray(design_matrix("y ~ xb + x1 + x2", d))
    y = d.y.to_numpy()
    q = XtX.qr(X)
    assert q._centered is not None
    Xt = X - np.r_[0, X[:, 1:].mean(axis=0)]
    T = np.eye(4)
    T[0, 1:] = -X[:, 1:].mean(axis=0)
    bt = np.linalg.lstsq(Xt, y, rcond=None)[0]
    np.testing.assert_allclose(q.coef(y), T @ bt, rtol=1e-8, atol=1e-8)
    Ri = scipy.linalg.solve_triangular(q.R(), np.eye(4))
    V0 = T @ np.linalg.inv(Xt.T @ Xt) @ T.T
    sd = np.sqrt(np.outer(np.diag(V0), np.diag(V0)))
    assert np.max(np.abs(Ri @ Ri.T - V0) / sd) < 1e-7


def test_well_conditioned_not_centered(d):
    assert XtX.qr(design_matrix("y ~ x1 + f", d))._centered is None


def test_centering_does_not_change_pivot(d):
    D = design_matrix("y ~ xb + x1 + x3 + x4", d, ensure_full_rank=False)
    q = XtX.qr(D)
    X = np.asarray(D)
    assert q.rank == len(_independent(X)) == 4
    assert list(q.pivot[: q.rank]) == _independent(X)
    assert q.pivot[-1] == 4


def test_overflow_and_underflow_columns():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(60, 4))
    X[:, 1] *= 1e200
    X[:, 2] *= 1e-200
    X[:, 3] = X[:, 0] * 3
    q = XtX.qr(X)
    assert q.rank == 3
    assert list(q.pivot) == [0, 1, 2, 3]
    y = rng.normal(size=60)
    Xs = X[:, :3] / np.array([1, 1e200, 1e-200])
    b = np.linalg.lstsq(Xs, y, rcond=None)[0] / np.array([1, 1e200, 1e-200])
    got = q.coef(y)
    np.testing.assert_allclose(got[:3], b, rtol=1e-9)
    assert np.isnan(got[3])
    np.testing.assert_allclose(q.fitted(y), Xs @ (b * np.array([1, 1e200, 1e-200])), rtol=1e-9, atol=1e-12)



@pytest.mark.parametrize("a", [1e-200, 1e-310, 1e200])
def test_extreme_scalar(a):
    q = XtX.qr(np.array([[a]]))
    assert q.rank == 1
    np.testing.assert_allclose(q.coef(np.array([a])), [1.0], rtol=1e-12)
    np.testing.assert_allclose(q.solve(np.array([a])), [1.0], rtol=1e-12)
    np.testing.assert_allclose(q.R(), [[a]], rtol=1e-12)
    np.testing.assert_allclose(q.fitted(np.array([a])), [a], rtol=1e-12)


def test_extreme_mixed_columns():
    # exact data: integers times powers of two, one column subnormal
    # (2^1040 overflows), a zero column in the middle
    rng = np.random.default_rng(11)
    K = rng.integers(-1000, 1000, size=(30, 3)).astype(float)
    sc = np.array([0.0, -1040.0, 600.0])
    X = np.ldexp(K, sc.astype(int))
    X = np.column_stack([X[:, 0], np.zeros(30), X[:, 1], X[:, 2]])
    q = XtX.qr(X)
    assert q.rank == 3
    assert list(q.pivot) == [0, 2, 3, 1]
    y = 3 * X[:, 2]
    b = q.coef(y)
    assert np.isnan(b[1])
    np.testing.assert_allclose(b[[0, 2, 3]] * np.ldexp(1.0, [0, 0, 600]), [0, 3, 0], atol=1e-9)
    np.testing.assert_allclose(q.fitted(y), y, rtol=1e-9)
    # R: that of the integer columns, scaled back by the powers of two
    Rk = np.abs(scipy.linalg.qr(K, mode="r")[0][:3])
    Rq = np.abs(q.R())[:3, :3]
    np.testing.assert_allclose(np.ldexp(Rq, -sc.astype(int)[None, :]), Rk, rtol=1e-9, atol=1e-9 * Rk.max())


def _sources():
    rng = np.random.default_rng(3)
    big = np.asfortranarray(rng.normal(size=(8, 5)))
    yield "fortran", np.asfortranarray(rng.normal(size=(6, 3))), lambda A: XtX.from_array(A)
    yield "c", rng.normal(size=(6, 3)), lambda A: XtX.from_array(A)
    yield "view", big[:, 1:4], lambda A: XtX.from_array(A)
    yield "scaled", np.asfortranarray(rng.normal(size=(6, 3))), \
        lambda A: np.arange(1.0, 7.0) * XtX.from_array(A)
    yield "extreme", np.asfortranarray(rng.normal(size=(6, 3)) * [1, 1e-310, 1e200]), \
        lambda A: XtX.from_array(A)
    yield "centered", np.asfortranarray(np.column_stack([np.ones(6), 1e6 + rng.normal(size=(6, 2))])), \
        lambda A: XtX.from_array(A)


@pytest.mark.parametrize("name,A,make", list(_sources()), ids=[s[0] for s in _sources()])
def test_factor_reads_a_snapshot(name, A, make):
    # changing the caller's array after qr() does not change the results
    D = make(A)
    q = XtX.qr(D)
    y = np.linspace(-1, 2, D.n)
    Y = np.column_stack([y, y**2])
    def res():
        # (coefficients of the 1e-310 column overflow)
        with np.errstate(over="ignore"):
            return [q.coef(y), q.fitted(Y), q.resid(y), q.qty(y), q.Q(), q.R(), q.solve(y)]
    before = res()
    A[:] = 7.0
    for u, v in zip(before, res()):
        np.testing.assert_array_equal(u, v)


def test_snapshot_only_when_shared():
    A = np.asfortranarray(np.arange(1.0, 7.0).reshape(3, 2))
    D = XtX.from_array(A)
    assert XtX.qr(D)._x._dense is not D._dense
    assert D.__array__(copy=False).flags.writeable
    # a C-contiguous array is copied when the design is made: no other copy
    D = XtX.from_array(np.ascontiguousarray(A))
    assert XtX.qr(D)._x._dense is D._dense
    assert not D.__array__(copy=False).flags.writeable
    assert XtX.qr(D[[0, 1, 2]])._x._dense is not D._dense
    # rows selected by D[i] are a copy: no other copy
    S = D[[0, 2]]
    assert XtX.qr(S)._x._dense is S._dense


def test_constructor_storage_is_snapshot():
    # the public constructor keeps the caller's array: qr() factors a copy
    A = np.asfortranarray([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])
    D = XtX.Design(dense=A)
    q = XtX.qr(D)
    y = np.array([1.0, -1.0, 2.0])
    before = [q.coef(y), q.fitted(y), q.R()]
    A[:] = 0.0
    for u, v in zip(before, [q.coef(y), q.fitted(y), q.R()]):
        np.testing.assert_array_equal(u, v)
    assert D.__array__(copy=False).flags.writeable


def test_solve():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(5, 5))
    q = XtX.qr(A)
    np.testing.assert_allclose(q.solve(), np.linalg.inv(A), rtol=1e-8, atol=1e-10)
    b = rng.normal(size=5)
    np.testing.assert_allclose(q.solve(b), np.linalg.solve(A, b), rtol=1e-9)
    # a tall full-rank design: the least squares solution
    X = rng.normal(size=(20, 3))
    np.testing.assert_allclose(XtX.qr(X).solve(X[:, 0]), [1, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match="singular"):
        XtX.qr(np.column_stack([A[:, :2], A[:, 0]])).solve(b)
    with pytest.raises(ValueError, match="square"):
        XtX.qr(X).solve()


def test_errors_and_repr(d):
    X = np.random.default_rng(0).normal(size=(10, 3))
    X[2, 1] = np.nan
    with pytest.raises(ValueError, match="NA/NaN/Inf"):
        XtX.qr(X)
    q = XtX.qr(np.random.default_rng(0).normal(size=(10, 3)))
    with pytest.raises(ValueError, match="finite"):
        q.coef(np.r_[np.nan, np.ones(9)])
    with pytest.raises(ValueError, match="one row per row"):
        q.coef(np.ones(9))
    with pytest.raises(ValueError, match="tol"):
        XtX.qr(np.eye(2), tol=-1)
    # (the design is `x`, as in the other functions and in R: `D` is no argument)
    with pytest.raises(TypeError):
        XtX.qr(D=np.eye(2))
    np.testing.assert_array_equal(XtX.qr(x=np.eye(2), tol=1e-9).R(), XtX.qr(np.eye(2), 1e-9).R())
    assert "rank 3" in repr(q)


def test_zero_rank():
    q = XtX.qr(np.zeros((5, 2)))
    assert q.rank == 0
    np.testing.assert_array_equal(q.fitted(np.ones(5)), np.zeros(5))
    assert np.all(np.isnan(q.coef(np.ones(5))))


def test_core_chol_pivot_matches_rule():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(30, 5))
    X[:, 3] = X[:, 1] + X[:, 0]
    G = X.T @ X
    nan = np.full(5, np.nan)
    # the dependent column is a suspect: listed, not judged from G
    R, rank, pv, sus = _core.chol_pivot(G, 1e-7, 30, nan)
    assert rank == 4 and list(pv) == [1, 2, 3, 5, 4] and list(sus) == [4]
    np.testing.assert_allclose(R[:3, :3].T @ R[:3, :3], G[:3, :3])
    # known to be zero: not a suspect
    G0 = G.copy()
    G0[3] = G0[:, 3] = 0
    for dres, k in ((nan, 1), (np.array([np.nan, np.nan, np.nan, 0, np.nan]), 0)):
        R, rank, pv, sus = _core.chol_pivot(G0, 1e-7, 30, dres)
        assert rank == 4 and list(pv) == [1, 2, 3, 5, 4] and len(sus) == k
    # with two rows, the columns after the first two taken are not tested
    R, rank, pv, sus = _core.chol_pivot(G, 1e-7, 2, nan)
    assert rank == 2 and list(pv) == [1, 2, 3, 4, 5]


def test_combination_of_nearly_equal_columns_is_dropped():
    # rounding in X'X is larger than the residual of the last column (the
    # doubles of r/inst/tinytest/test_qr.R, where lm() has rank 3)
    for k, q, s in ((7919, 13, 1e4), (7919, 101, 1e5), (104729, 101, 1e4), (57, 1009, 1e5)):
        m = np.cumsum((np.arange(1, 402) * k) % q - (q - 1) / 2)
        price, lagged = (100 + m / s)[1:], (100 + m / s)[:-1]
        X = np.column_stack([np.ones(400), price, lagged, price - lagged])
        for D in (XtX.from_array(X), 2.0 * XtX.from_array(X), XtX.from_array(X[:, 1:])):
            f = XtX.qr(D)
            assert f.rank == D.shape[1] - 1 and f.pivot[-1] == np.max(f.pivot), (k, q, s)


def _lm(X, tol=1e-7):
    """The columns kept by lm() and their residual norms, in rational arithmetic."""
    from fractions import Fraction

    keep, ortho = [], []
    for j, a in enumerate([Fraction(float(v)) for v in col] for col in X.T):
        r = a
        for q, qq in ortho:
            c = sum(u * v for u, v in zip(q, a)) / qq
            r = [u - c * v for u, v in zip(r, q)]
        rr = sum(u * u for u in r)
        if rr > 0 and rr >= Fraction(tol)**2 * sum(u * u for u in a):
            keep.append(j)
            ortho.append((r, rr))
    return keep, np.array([float(qq) for _, qq in ortho])**.5


def _check(D, y, keep=None, r=None):
    """qr(D): the residuals and the diagonal of R of a Householder QR of the columns kept, and Q'Q = I."""
    X = np.asarray(D)
    q = XtX.qr(D)
    if keep is not None:
        assert q.pivot[:q.rank].tolist() == list(keep)
    X = X[:, q.pivot[:q.rank]]
    Q, R = np.linalg.qr(X)
    e = y - Q @ (Q.T @ y)
    np.testing.assert_allclose(np.diag(q.R())[:q.rank], np.abs(np.diag(R)) if r is None else r, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(q.resid(y)), np.linalg.norm(e), rtol=1e-6)
    np.testing.assert_allclose(q.Q().T @ q.Q(), np.eye(q.rank), atol=1e-6)
    return q


@pytest.mark.parametrize("low,high,degree", [(3, 4, 5), (3, 4, 6), (3, 4, 8), (1, 2, 9), (-9, -3, 9)])
@pytest.mark.parametrize("formula", [False, True])
def test_powers_of_a_variable(low, high, degree, formula):
    # X'X has few digits left, or none
    d = pd.DataFrame({"x": np.linspace(low, high, 40)})
    X = np.vander(d.x, degree + 1, increasing=True)
    if formula:
        X = design_matrix("~ x + " + " + ".join(f"I(x**{k})" for k in range(2, degree + 1)), d)
    _check(X, np.sin(3 * d.x.to_numpy()), *_lm(np.asarray(X)))


def test_trends_by_unit(monkeypatch):
    # (seconds since 1970) X'X can judge no trend, but the data judge them together, not one after the other
    calls, resid2 = [], XtX._qr._resid2
    monkeypatch.setattr(XtX._qr, "_resid2", lambda *a: calls.append(a) or resid2(*a))
    r = np.random.default_rng(1)
    d = pd.DataFrame({"unit": pd.Categorical(np.repeat(np.arange(40), 20)), "t": 1.7e9 + r.uniform(0, 3600, 800)})
    D = design_matrix("~ unit * t", d)
    X = np.asarray(D).copy()
    X[:, 40:] -= 1.7e9 * (X[:, 40:] != 0)
    e = d.t.to_numpy() * r.normal(size=800)
    e -= X @ np.linalg.lstsq(X, e, rcond=None)[0]
    for A in (D, np.asarray(D)):
        calls.clear()
        q = XtX.qr(A)
        assert q.rank == 80 and len(calls) == 1
        np.testing.assert_allclose(q.resid(e), e, atol=1e-6 * np.abs(e).max())


def test_core_qr_passes():
    # one of two nearly equal columns beside a factor is measured in the data, whatever the number of levels
    r = np.random.default_rng(2)
    x = r.normal(size=600)
    X = np.column_stack([np.ones(600), x, x + 1e-6 * r.normal(size=600), np.eye(30)[r.integers(0, 30, 600)][:, 1:]])
    R, W, order = _core.qr_split(X.T @ X)
    assert W.shape == (32, 1) and order.tolist() == [1, 2, *range(4, 33), 3]
    R, W, again = _core.qr_pass(R, W, X.T @ (X @ W), order, 1e-7)
    if again:
        R, W, again = _core.qr_pass(R, W, X.T @ (X @ W), order, 1e-7)
    assert not again
    A = np.empty_like(R)
    A[:, order - 1] = R
    R, rank, pivot = _core.qr_rule(A, 600, 1e-7)
    assert rank == 32 and pivot.tolist() == list(range(1, 33))
    np.testing.assert_allclose(np.diag(R), np.abs(np.diag(np.linalg.qr(X)[1])), rtol=1e-9)
    assert _core.qr_split(np.zeros((1, 1))) is None
    assert _core.qr_pass(A, W, np.full_like(W, np.nan), order, 1e-7) is None
    with pytest.raises(ValueError):
        _core.qr_pass(R, W[:3], W, order, 1e-7)


def test_core_qr_rule():
    X = np.array([[3., 6., 0., 1.], [4., 8., 1., 0.], [0., 0., 0., 1.]])
    rule = lambda *a: [v.tolist() if isinstance(v, np.ndarray) else v for v in _core.qr_rule(*a)[1:]]
    # as dqrdc2: a column that fails is moved to the end, and so are the zero ones (here 2 and 6)
    assert rule(X, 10, 1e-7, np.int32([1, 3, 4, 5]), 6) == [3, [1, 4, 5, 2, 3, 6]]
    R = _core.qr_rule(X, 10, 1e-7)[0][:, :3]
    np.testing.assert_allclose(R.T @ R, X[:, [0, 2, 3]].T @ X[:, [0, 2, 3]], atol=1e-14)
    assert np.all(np.diag(R) > 0) and np.all(np.tril(R, -1) == 0)
    # no test after min(n, p) columns, and a tie is kept
    assert rule(X, 2, 1e-7) == [2, [1, 3, 4, 2]]
    assert rule(np.array([[1., 1.], [0., 1.]]), 9, np.sqrt(.5)) == [2, [1, 2]]
    with pytest.raises(ValueError):
        rule(X, 2, 1e-7, np.int32([2, 1, 3, 4]), 4)


def test_core_qr_settled():
    one, tol = np.ones(1), 1e-7
    judge = lambda res, step, last: _core.qr_settled(res * one, one, step * one, last * one, tol)
    assert judge(1e-8, 0.9, 1.) == 1  # below the rule: dependent whatever comes next
    assert judge(1e-3, 1e-5, 1.) == 1  # the next correction is far smaller than the residual
    assert judge(1e-6, 1e-2, 1.) == 0
    assert judge(1e-6, 1e-7, 1e-2) == 1
    assert judge(1e-6, 1e-2, 1e-2) == judge(1e6, 10., 1.) == judge(np.nan, np.nan, 1.) == -1


@pytest.mark.parametrize("dense", [False, True])
def test_centered_coef_refined_far_response(dense):
    # (qbtn) the coefficients of a centered design are refined even when the
    # centered factor is well conditioned: a response far from zero (y ~ 1e9)
    # loses accuracy in X~'Y. Integer data, so that the exact least squares
    # solution comes from exact integer sums; nine responses, and the median
    # error in standard errors (about 3e-8 unrefined, 3e-9 refined).
    from XtX import _qr
    rng = np.random.default_rng(11)
    n = 1000
    xc = rng.integers(-100, 101, n)
    E = rng.integers(-20, 21, (n, 9))
    d = pd.DataFrame(dict(x=1e5 + xc, y=1e9 + 3 * xc + E[:, 0]))
    Y = 1e9 + 3 * xc[:, None] + E
    D = design_matrix("y ~ x", d)
    if dense:
        D = XtX.from_array(np.asfortranarray(np.asarray(D, dtype=float)))
    q = XtX.qr(D)
    assert q._centered is not None
    assert _qr._kappa2(q._centered["Rt"]) <= 64
    B = q.coef(Y)
    err = []
    for j in range(9):
        yc = E[:, j] + 3 * xc  # y - 1e9, exact integers
        den = n * int(np.sum(xc * xc)) - int(np.sum(xc)) ** 2
        b = (n * int(np.sum(xc * yc)) - int(np.sum(xc)) * int(np.sum(yc))) / den
        a = 1e9 + (np.sum(yc) - b * (n * 1e5 + np.sum(xc))) / n
        s = np.sqrt(np.sum((Y[:, j] - a - b * d.x) ** 2) / (n - 2))
        se = s * np.array([np.sqrt(1 / n + d.x.mean() ** 2 / (den / n)), 1 / np.sqrt(den / n)])
        err.append(np.max(np.abs(B[:, j] - [a, b]) / se))
    assert np.median(err) < 7e-9, np.median(err)


@pytest.mark.parametrize("dense", [False, True])
def test_refine_overflow_keeps_finite(dense):
    # (qbtn, Roborev 1320) a refinement step whose residual overflows keeps
    # the last finite coefficients, for that response only: the centered
    # solve is finite (mean(y), 0) where y - X b overflows in the middle row
    d = pd.DataFrame(dict(x=1e5 + np.array([-1.0, 0.0, 1.0]), y=[1.4e308, -1.4e308, 1.4e308]))
    D = design_matrix("y ~ x", d)
    if dense:
        D = XtX.from_array(np.asfortranarray(np.asarray(D, dtype=float)))
    q = XtX.qr(D)
    assert q._centered is not None
    Y = np.c_[d.y, [1.0, 2.0, 4.0]]
    B = q.coef(Y)
    assert np.all(np.isfinite(B))
    np.testing.assert_allclose(B[:, 0], [1.4e308 / 3, 0.0], rtol=1e-12, atol=0)
    X = np.c_[np.ones(3), d.x]
    np.testing.assert_allclose(B[:, 1], np.linalg.lstsq(X, Y[:, 1], rcond=None)[0], rtol=1e-8)
    np.testing.assert_allclose(q.coef(d.y.to_numpy()), [1.4e308 / 3, 0.0], rtol=1e-12, atol=0)


@pytest.mark.parametrize("x,y", [(1e100, 1e220), (1e-100, 1e-230), (1e200, 1e300), (1e-200, 1e-300)])
def test_response_range(x, y):
    q = XtX.qr(np.full((4, 1), x))
    Y = np.tile([y, 1., 0.], (4, 1))
    np.testing.assert_allclose(q.coef(Y), Y[:1] / x, atol=0)
    np.testing.assert_allclose(q.fitted(Y), Y, atol=0)
    np.testing.assert_allclose(q.qty(Y), Y[:1] * 2, atol=0)
    np.testing.assert_allclose(q.qy(Y[:1]), Y / 2, atol=0)
    assert np.max(np.abs(q.resid(Y[:, 0]) / y)) < 1e-12


def test_mixed_response_range():
    y = np.array([1e220, 1e-230, 0., 7.])
    q = XtX.qr(np.eye(4))
    for op in (q.coef, q.fitted, q.qty, q.qy):
        np.testing.assert_array_equal(op(y), y)


def test_response_bands():
    assert _core.response_split(np.array([[1e-120, -1e120, 0.]])) is None
    y = np.array([[np.nextafter(0., 1.), 0.], [-np.finfo(float).max, 0.], [1., 0.]])
    parts, mask = _core.response_split(y)
    assert parts.shape == (3, 4)
    assert _core.response_split(parts) is None
    np.testing.assert_array_equal(_core.response_restore(parts, mask, None), y)
    for invalid in (mask[:1], mask + 1, mask * 0):
        with pytest.raises(ValueError, match="bands"):
            _core.response_restore(parts, invalid, None)
    with pytest.raises(ValueError, match="exponents"):
        _core.response_restore(parts, mask, np.zeros(2, dtype=int))


def test_scaled_column_norms():
    a = np.array([[3e200, 3e-200, 0.], [4e200, 4e-200, 0.]])
    np.testing.assert_allclose(_core.col_norms(a), [5e200, 5e-200, 0.], rtol=1e-15, atol=0)
    np.testing.assert_array_equal(_core.col_norms(a[:0]), np.zeros(3))


def test_center_transform():
    assert [_core.center_rows(p) for p in (1, 2000, 2001)] == [200, 8000, 0]
    T = np.array([[1., -2., -3., 6.], [0., 1., 0., -3.], [0., 0., 1., -2.], [0., 0., 0., 1.]])
    member = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=np.int32)
    K = np.sign(T)
    noisy = T + 1e-12 * (T == 0)
    np.testing.assert_array_equal(_core.center_check(noisy, T, noisy), T)
    assert _core.center_check(T, K, T) is None
    assert _core.center_check(T, T, T.T) is None
    np.testing.assert_array_equal(_core.center_closed(K, member, [2., 3.], T), T)
    assert _core.center_closed(K, member, [2., 4.], T) is None
    with pytest.raises(ValueError, match="dimensions"):
        _core.center_closed(K, member[:, :-1], [2., 3.], T)


@pytest.mark.parametrize("formula", ["~ x1", "~ x1 + x4 + f", "~ xb"])
def test_within_a_fused_block(d, formula):
    # (x4 is redundant, and xb far from zero: their residual norms come from the rows)
    D = design_matrix(formula, d, ensure_full_rank=False)
    y = d.y.to_numpy()
    b = np.ones(D.p)
    q = XtX.qr(np.sqrt(d.w.to_numpy()) * D)
    with XtX.design_fuse() as out:
        p = XtX.qr(np.sqrt(d.w.to_numpy()) * D)
        out.output(coef=p.coef(y), resid=p.resid(y - D @ b), xtx=D.crossprod())
    np.testing.assert_array_equal(out["coef"], q.coef(y))
    np.testing.assert_array_equal(out["resid"], q.resid(y - D @ b))


@pytest.mark.parametrize("shift", [0.0, 1e6])
@pytest.mark.parametrize("dense", [False, True])
def test_pickle(shift, dense):
    import copy
    import pickle

    rng = np.random.default_rng(3)
    x = shift + rng.normal(size=40)
    D = XtX.from_blocks([dict(names=["1"]), dict(names=["x"], values=[x]),
                         dict(names=["b"], positions=[1], codes=rng.integers(0, 2, 40))], n=40)
    if dense:
        D = XtX.from_array(np.asarray(D))
    y = rng.normal(size=40)
    q = XtX.qr(D)
    assert (q._centered is not None) == (shift > 0)
    for q2 in (pickle.loads(pickle.dumps(q)), copy.deepcopy(q)):
        np.testing.assert_array_equal(q2.coef(y), q.coef(y))
        np.testing.assert_array_equal(q2.fitted(y), q.fitted(y))
