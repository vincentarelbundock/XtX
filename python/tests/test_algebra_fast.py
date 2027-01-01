"""Joint rows with skipped or unaligned terms, checked against explicit entries."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from _roundoff import assert_within_roundoff

import XtX
from XtX import quadratic_diagonal
from XtX import _core
from XtX._algebra import _core_design, _jspec
from XtX._rows import _CROSSPROD, _DENSE, _FINITE, _MULT, _QUAD


def bits(a):
    """The bits of the values, every NaN alike (C leaves the sign and payload of a NaN that meets
    another to the compiler's choice of operand order)."""
    a = np.array(a, dtype=np.float64)
    a[np.isnan(a)] = np.nan
    return a.view(np.uint64)


def same_bits(a, b):
    np.testing.assert_array_equal(bits(a), bits(b))


def data(rng, n=80, nan=False, big=False):
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n),
                      "f": rng.choice(list("abc"), n), "g": rng.choice(list("uv"), n)})
    if nan:
        d.loc[[3, 10], "z"] = np.nan
        d.loc[[5], "z"] = np.inf
    if big:
        d.loc[[2, 9], "z"] = 1e300
    return d


FORMULA = "~ x * f + z + I(z**2) + z:g + f:g"


def product(got, left, right):
    expected = (left @ right).astype(np.float64)
    assert_within_roundoff(got, expected, abs(left) @ abs(right), left.shape[1])


def quad(got, X, V):
    # The public row form can overflow on an individual projected term.
    terms = ((X @ V) * X).astype(np.float64)
    expected = terms.sum(1, dtype=np.longdouble).astype(np.float64)
    absolute = ((abs(X) @ abs(V)) * abs(X)).sum(1)
    assert_within_roundoff(got, expected, absolute, np.count_nonzero(X, axis=1)**2)


def check_products(J, X, rng):
    n, p = J.shape
    b, B = rng.normal(size=p), rng.normal(size=(p, 3))
    y, Y = rng.normal(size=n), rng.normal(size=(n, 2))
    w = rng.uniform(size=n)
    A = rng.normal(size=(p, p))
    V = A @ A.T / p
    g = XtX.design_groups(J._parts[0][0], np.arange(n) % 4)
    same_bits(np.asarray(J), X)
    assert XtX.design_finite(J) == np.isfinite(X).all()
    X = X.astype(np.longdouble)
    bi, wi = b.copy(), w.copy()
    bi[0], wi[1] = np.inf, np.nan
    for v in (b, B, bi):
        product(J @ v, X, v)
    for v in (y, Y, wi):
        product(J.T @ v, X.T, v)
    product(J.crossprod(), X.T, X)
    for weight in (w, wi):
        product(J.crossprod(weights=weight), X.T, weight[:, None] * X)
    quad(quadratic_diagonal(J, V), X, V)
    assert_within_roundoff(J.sum(), X.sum(0), abs(X).sum(0), n)
    assert_within_roundoff(J.sum(axis=1), X.sum(1), abs(X).sum(1), p)
    product(J.sum(weights=w), X.T, w)
    weights = w.astype(np.longdouble)
    product(XtX.design_statistic(J, "mean", weights=w), X.T, weights / weights.sum())
    grouped = g.T @ J
    assert grouped.shape == (g.G, p)
    for k, values in enumerate(grouped, 1):
        rows = X[g.codes == k]
        assert_within_roundoff(values, rows.sum(0), abs(rows).sum(0), len(rows))


def unaligned(D):
    """The same terms of a _core.Design with an empty term at the end: the designs no longer have the same terms, so the
    kernels list every joint row the general way, with the same entries in the same order."""
    _, (n, p, terms) = D.__reduce__()
    return _core.Design(n, p, terms + [(p, 0, [("n", 0, np.zeros((n, 0)))])])


def without_skip(monkeypatch, f):
    """f() with every term of every combination listed."""
    def spec(s):
        return s if s[2] is None else (unaligned(s[0]), *s[1:])

    rows, quad_sel, gram_sel = _core.rows, _core.quad_sel, _core.gram_sel
    with monkeypatch.context() as m:
        m.setattr(_core, "rows", lambda op, s, *a: rows(op, spec(s), *a))
        m.setattr(_core, "quad_sel", lambda s, *a: quad_sel(spec(s), *a))
        m.setattr(_core, "gram_sel", lambda a, b, *r: gram_sel(spec(a), b and spec(b), *r))
        return f()


def left_out(J, op, A=None):
    """The positions of the terms that the product `op` with operand `A` leaves out."""
    times = 1.0 if op == "gram" else J.p * float(np.abs(A).max()) if op == _QUAD else -1.0
    return set(np.flatnonzero(~_core.needed_terms(_jspec(J, None), times)))


def check_layouts(monkeypatch, J, seed=0):
    X = without_skip(monkeypatch, lambda: np.asarray(J))

    def run():
        with np.errstate(invalid="ignore", over="ignore"):
            check_products(J, X, np.random.default_rng(seed))

    run()
    without_skip(monkeypatch, run)


def test_identical_terms_left_out(monkeypatch):
    rng = np.random.default_rng(1)
    d = data(rng)
    D = design_matrix(FORMULA, d)
    D1, D0 = design_matrix(D, d.assign(x=d.x + 1)), design_matrix(D, d)
    J = D1 - D0
    names = [t.name if hasattr(t, "name") else None for t in D._structure.terms]
    same = left_out(J, _MULT)
    # x and x:f change; the intercept, f, z, z**2, z:g and f:g are the same in both designs
    kept = sorted(set(range(len(D._structure.terms))) - same)
    assert len(kept) == 2, names
    assert left_out(J, "gram") == same and left_out(J, _QUAD, np.eye(D.p)) == same
    check_layouts(monkeypatch, J)
    # scales that cancel row by row are left out as well; others are not
    s = rng.uniform(0.5, 2, size=D.n)
    assert left_out(s * D1 - s * D0, _MULT) == same
    check_layouts(monkeypatch, s * D1 - s * D0)
    assert not left_out(s * D1 - D0, _MULT)
    assert not left_out(D1 + D0, _MULT)
    check_layouts(monkeypatch, s * D1 - D0)
    # a scale of the whole combination, applied after the difference or moved into the operands
    check_layouts(monkeypatch, s * (D1 - D0))
    check_layouts(monkeypatch, np.full(D.n, 1e200) * (D1 - D0))
    # a design minus itself: every term, exact zeros
    Z = D - D
    assert len(left_out(Z, _MULT)) == len(D._structure.terms)
    check_layouts(monkeypatch, Z)
    assert np.all(Z @ np.ones(D.p) == 0) and np.all(Z.crossprod() == 0)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_identical_terms_nonfinite_and_large(monkeypatch):
    rng = np.random.default_rng(2)
    # NaN and Inf in terms that are the same in both designs: those terms stay, and the
    # zeros of the others meet their NaN in the Gram matrix and the quadratic diagonal
    d = data(rng, nan=True)
    D = design_matrix(FORMULA, d, na_action="ignore")
    J = design_matrix(D, d.assign(x=d.x + 1)) - design_matrix(D, d)
    same = left_out(J, _MULT)
    assert same and not left_out(J, "gram") and not left_out(J, _QUAD, np.eye(D.p))
    check_layouts(monkeypatch, J)
    assert np.isnan(J.crossprod()).any()
    # entries too large for the products to be regrouped safely: not left out
    d = data(rng, big=True)
    D = design_matrix(FORMULA, d)
    J = design_matrix(D, d.assign(x=d.x + 1)) - design_matrix(D, d)
    check_layouts(monkeypatch, J)
    assert not left_out(J, _QUAD, np.eye(D.p))


def test_every_row_counts(monkeypatch):
    # one row that differs, or one that is not finite, far from the first ones: on one thread and on four
    n = 5000
    rng = np.random.default_rng(4)
    d = data(rng, n=n)
    D = design_matrix(FORMULA, d)
    D0, far = design_matrix(D, d), d.z.to_numpy().copy()
    far[-1] += 1.0
    J = design_matrix(D, d.assign(x=d.x + 1)) - D0
    K = design_matrix(D, d.assign(x=d.x + 1, z=far)) - D0
    # z, z**2 and z:g are needed as well
    assert len(left_out(J, _MULT)) == 6 and len(left_out(K, _MULT)) == 3
    s = np.ones(n)
    s[-1] = 2.0
    assert not left_out(s * design_matrix(D, d) - D0, _MULT)
    old, threads = _core.min_chunk_rows(64), XtX.options()["threads"]
    try:
        for T in (1, 4):
            XtX.options(threads=T)
            check_layouts(monkeypatch, J)
            check_layouts(monkeypatch, K)
    finally:
        _core.min_chunk_rows(old)
        XtX.options(threads=threads)


def test_zeros_with_a_sign(monkeypatch):
    # -0 in a term that cancels gives +0; two scales +0 do not cancel, as -0 - 0 is -0
    d = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [-0.0, 0.0, -4.0]})
    D = design_matrix("~ x + z", d)
    J = design_matrix(D, d.assign(x=d.x + 1)) - design_matrix(D, d)
    assert left_out(J, _DENSE) == {0, 2}
    check_layouts(monkeypatch, J)
    # A cancelled +0 becomes -0 under a negative scale of the joint row.
    outer = np.array([-1., 1., -2.])
    expected = outer[:, None] * np.asarray(J)
    assert np.signbit(expected[0, [0, 2]]).all()
    same_bits(np.asarray(outer * J), expected)
    s = np.array([0.0, 1.0, 1.0])
    Z = XtX.DesignCombination([(design_matrix(D, d), s), (design_matrix(D, d), np.array([0.0, -1.0, -1.0]))])
    assert not left_out(Z, _DENSE)
    same_bits(np.asarray(Z)[0], 0.0 * np.asarray(D)[0] + 0.0 * np.asarray(D)[0])
    check_layouts(monkeypatch, Z)


def test_identical_terms_column_subsets(monkeypatch):
    rng = np.random.default_rng(3)
    d = data(rng)
    D = design_matrix(FORMULA, d)
    J = design_matrix(D, d.assign(x=d.x + 1, f="b")) - design_matrix(D, d)
    p = D.p
    for j in ([1, 2, 3], [0, 5, 5, 1], list(range(p - 1, -1, -2))):
        Jc = J[:, j]
        q = len(j)
        b = rng.normal(size=q)
        A = rng.normal(size=(q, q))
        V = A @ A.T
        w = rng.uniform(size=D.n)
        entries = np.asarray(J)[:, j]
        X = entries.astype(np.longdouble)

        def run():
            same_bits(np.asarray(Jc), entries)
            product(Jc @ b, X, b)
            quad(quadratic_diagonal(Jc, V), X, V)
            product(Jc.crossprod(weights=w), X.T, w[:, None] * X)
            assert_within_roundoff(Jc.sum(), X.sum(0), abs(X).sum(0), len(X))

        run()
        without_skip(monkeypatch, run)


def test_cancellation_unchanged():
    # identical entries still cancel exactly within a term that changes
    d = pd.DataFrame({"x": np.linspace(1e8, 1e8 + 10, 11), "f": list("abcabcabcab"), "z": np.arange(11.0)})
    D = design_matrix("~ x * f + z", d)
    x1 = d.x.to_numpy().copy()
    x1[::2] += 1e-3  # half of the rows change
    D1 = design_matrix(D, d.assign(x=x1))
    J = D1 - D
    X = np.asarray(D1) - np.asarray(D)
    b = np.array([1.0, 1e3, -2.0, 3.0, 5.0, 7.0, 1.0])
    r = J @ b
    assert np.all(r[1::2] == 0)
    np.testing.assert_allclose(r, X @ b, rtol=1e-15, atol=0)
    q = quadratic_diagonal(J, np.eye(D.p))
    assert np.all(q[1::2] == 0)
    np.testing.assert_allclose(q, np.sum(X * X, axis=1), rtol=1e-15, atol=0)


# ----------------------------------------------------------------------
# Aligned and unaligned native layouts against explicit joint rows
# ----------------------------------------------------------------------


def rows_both(op, d1, d2, A=None, s1=None, s2=None, grp=None, G=1, T=1):
    a = _core.rows(op, (d1, s1, d2, s2, None), A, grp, G, T)
    b = _core.rows(op, (unaligned(d1), s1, d2, s2, None), A, grp, G, T)
    return a, b


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("seed", range(6))
def test_aligned_and_unaligned_joint_rows(seed):
    rng = np.random.default_rng(seed)
    n = 300
    d = data(rng, n=n, nan=seed % 2 == 1, big=seed % 3 == 2)
    D = design_matrix(FORMULA + " + x:z", d, na_action="ignore")
    d1 = d.assign(x=np.where(rng.uniform(size=n) < 0.5, d.x + 1, d.x),
                  f=np.where(rng.uniform(size=n) < 0.3, "c", d.f), z=d.z * 2)
    if seed % 2:
        d1.loc[[4, 20], "x"] = np.nan
    D1, D0 = design_matrix(D, d1), design_matrix(D, d)
    p = D.p
    d1, d0 = _core_design(D1), _core_design(D0)
    b, B = rng.normal(size=(p, 1)), rng.normal(size=(p, 3))
    W = rng.uniform(size=(n, 2))
    A = rng.normal(size=(p, p))
    V = A @ A.T / p
    s = rng.normal(size=n)
    s_odd = s.copy(); s_odd[[0, 5]] = [np.inf, np.nan]; s_odd[7] = 0.0
    bi = b.copy(); bi[1] = np.inf
    grp = (np.arange(n) % 3 + 1).astype(np.int32)
    left, right = np.asarray(D1), np.asarray(D0)
    for s1, s2 in [(None, -np.ones(n)), (s, -s), (s_odd, -np.ones(n)), (None, s_odd), (None, None)]:
        X = (left if s1 is None else s1[:, None] * left) + (right if s2 is None else s2[:, None] * right)
        X = X.astype(np.longdouble)
        for T in (1, 4):
            def both(op, arg=None):
                return rows_both(op, d1, d0, arg, s1, s2, T=T)

            dense, other = both(_DENSE)
            same_bits(dense, other)
            np.testing.assert_array_equal(dense, X)
            for flags in both(_FINITE):
                np.testing.assert_array_equal(flags, np.isfinite(X).all(1))
            for coeff in (b, B, bi):
                for got in both(_MULT, np.asfortranarray(coeff)):
                    product(got, X, coeff)
            for y in (np.asfortranarray(W), W[:, 0] * W[:, 1]):
                for got in both(_CROSSPROD, y):
                    product(got, X.T, y.reshape(n, -1))
            for w in (W[:, 0].copy(), None):
                for left_handle in (d1, unaligned(d1)):
                    spec = (left_handle, s1, d0, s2, None)
                    got = _core.gram_sel(spec, None, w, None, 1, T).T
                    product(got, X.T, X if w is None else w[:, None] * X)
            for got in both(_QUAD, np.asfortranarray(V)):
                quad(got, X, V)
            for got in rows_both(_CROSSPROD, d1, d0, np.asfortranarray(W), s1, s2, grp, 3, T):
                assert got.shape == (p, 6)
                for k in range(3):
                    mask = grp == k + 1
                    product(got[:, 2*k:2*k + 2], X[mask].T, W[mask])
