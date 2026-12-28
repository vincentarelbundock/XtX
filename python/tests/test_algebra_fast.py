"""The fast paths of combinations: terms identical in both designs left out
(DesignCombination._skip) and the term-by-term joint rows of the C core
(jac_entries_aligned in core/rows.c). Both must give the bits of the general
joint-row kernel."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX._design import quadratic_diagonal
from XtX import _algebra, _core
from XtX._algebra import _CROSSPROD, _DENSE, _FINITE, _GRAM, _MULT, _QUAD, _RESPONSE, _terms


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
        d.loc[[7, 12], "f"] = None
    if big:
        d.loc[[2, 9], "z"] = 1e300
    return d


FORMULA = "~ x * f + z + I(z**2) + z:g + f:g"


def products(J, rng):
    """Every product of a combination that goes through the joint-row kernels."""
    n, p = J.shape
    b, B = rng.normal(size=p), rng.normal(size=(p, 3))
    y, Y = rng.normal(size=n), rng.normal(size=(n, 2))
    w = rng.uniform(size=n)
    A = rng.normal(size=(p, p))
    V = A @ A.T / p
    g = XtX.design_groups(J._parts[0][0], np.arange(n) % 4)
    out = [J @ b, J @ B, J.T @ y, J.T @ Y, J.sum(), J.sum(weights=w), J.sum(axis=1),
           J.crossprod(), J.crossprod(weights=w), quadratic_diagonal(J, V), np.asarray(J),
           g.T @ J, XtX.design_statistic(J, "mean", weights=w).to_numpy(),
           np.array([XtX.design_finite(J)], dtype=float)]
    # non-finite operands: the zero entries of every column meet them
    bi = b.copy(); bi[0] = np.inf
    wi = w.copy(); wi[1] = np.nan
    out += [J @ bi, J.T @ wi, J.crossprod(weights=wi)]
    return out


def without_skip(monkeypatch, f):
    with monkeypatch.context() as m:
        m.setattr(_algebra.DesignCombination, "_skip", lambda self, op, A: frozenset())
        return f()


def check_skip_bits(monkeypatch, J, seed=0):
    fast = products(J, np.random.default_rng(seed))
    ref = without_skip(monkeypatch, lambda: products(J, np.random.default_rng(seed)))
    for a, b in zip(fast, ref):
        same_bits(a, b)


def test_identical_terms_left_out(monkeypatch):
    rng = np.random.default_rng(1)
    d = data(rng)
    D = XtX.design_matrix(FORMULA, d)
    D1, D0 = XtX.design_matrix(D, d.assign(x=d.x + 1)), XtX.design_matrix(D, d)
    J = D1 - D0
    names = [t.name if hasattr(t, "name") else None for t in D._structure.terms]
    same = J._skip(_MULT, np.ones(D.p))
    # x and x:f change; the intercept, f, z, z**2, z:g and f:g are the same in both designs
    kept = sorted(set(range(len(D._structure.terms))) - set(same))
    assert len(kept) == 2, names
    check_skip_bits(monkeypatch, J)
    # scales that cancel row by row are left out as well; others are not
    s = rng.uniform(0.5, 2, size=D.n)
    assert (s * D1 - s * D0)._skip(_MULT, np.ones(D.p)) == same
    check_skip_bits(monkeypatch, s * D1 - s * D0)
    assert not (s * D1 - D0)._skip(_MULT, np.ones(D.p))
    assert not (D1 + D0)._skip(_MULT, np.ones(D.p))
    check_skip_bits(monkeypatch, s * D1 - D0)
    # a scale of the whole combination, applied after the difference or moved into the operands
    check_skip_bits(monkeypatch, s * (D1 - D0))
    check_skip_bits(monkeypatch, np.full(D.n, 1e200) * (D1 - D0))
    # a design minus itself: every term, exact zeros
    Z = D - D
    assert len(Z._skip(_MULT, np.ones(D.p))) == len(D._structure.terms)
    check_skip_bits(monkeypatch, Z)
    assert np.all(Z @ np.ones(D.p) == 0) and np.all(Z.crossprod() == 0)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_identical_terms_nonfinite_and_large(monkeypatch):
    rng = np.random.default_rng(2)
    # NaN, Inf and missing codes in terms that are the same in both designs: those terms stay, and the
    # zeros of the others meet their NaN in the Gram matrix and the quadratic diagonal
    d = data(rng, nan=True)
    D = XtX.design_matrix(FORMULA, d, na_action="ignore")
    J = XtX.design_matrix(D, d.assign(x=d.x + 1)) - XtX.design_matrix(D, d)
    same = J._skip(_MULT, np.ones(D.p))
    assert same and not J._skip(_GRAM, None) and not J._skip(_QUAD, np.eye(D.p))
    check_skip_bits(monkeypatch, J)
    assert np.isnan(J.crossprod()).any()
    # entries too large for the products to be regrouped safely: not left out
    d = data(rng, big=True)
    D = XtX.design_matrix(FORMULA, d)
    J = XtX.design_matrix(D, d.assign(x=d.x + 1)) - XtX.design_matrix(D, d)
    check_skip_bits(monkeypatch, J)
    assert not J._skip(_QUAD, np.eye(D.p))


def test_identical_terms_column_subsets(monkeypatch):
    rng = np.random.default_rng(3)
    d = data(rng)
    D = XtX.design_matrix(FORMULA, d)
    J = XtX.design_matrix(D, d.assign(x=d.x + 1, f="b")) - XtX.design_matrix(D, d)
    p = D.p
    for j in ([1, 2, 3], [0, 5, 5, 1], list(range(p - 1, -1, -2))):
        Jc = J[:, j]
        q = len(j)
        b = rng.normal(size=q)
        A = rng.normal(size=(q, q))
        V = A @ A.T
        w = rng.uniform(size=D.n)
        def run():
            return [Jc @ b, quadratic_diagonal(Jc, V), Jc.crossprod(weights=w), Jc.sum(), np.asarray(Jc)]
        for a, r in zip(run(), without_skip(monkeypatch, run)):
            same_bits(a, r)


def test_cancellation_unchanged():
    # identical entries still cancel exactly within a term that changes
    d = pd.DataFrame({"x": np.linspace(1e8, 1e8 + 10, 11), "f": list("abcabcabcab"), "z": np.arange(11.0)})
    D = XtX.design_matrix("~ x * f + z", d)
    x1 = d.x.to_numpy().copy()
    x1[::2] += 1e-3  # half of the rows change
    D1 = XtX.design_matrix(D, d.assign(x=x1))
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
# The term-by-term joint rows (core/rows.c), against the general kernel
# ----------------------------------------------------------------------


def unaligned(terms, n, p):
    """The same terms with an empty term at the end: the designs no longer have the same number of
    terms, so the kernel lists the joint rows the general way, with the same entries in the same order."""
    return terms + [(p, 0, [("n", 0, np.zeros((n, 0)))])]


def rows_both(op, n, p, t1, t2, A=None, s1=None, s2=None, grp=None, G=1, T=1):
    a = _core.rows(op, n, p, t1, A, grp, G, T, s1, t2, s2)
    b = _core.rows(op, n, p, unaligned(t1, n, p), A, grp, G, T, s1, t2, s2)
    return a, b


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("seed", range(6))
def test_aligned_joint_rows_bits(seed):
    rng = np.random.default_rng(seed)
    n = 300
    d = data(rng, n=n, nan=seed % 2 == 1, big=seed % 3 == 2)
    D = XtX.design_matrix(FORMULA + " + x:z", d, na_action="ignore")
    d1 = d.assign(x=np.where(rng.uniform(size=n) < 0.5, d.x + 1, d.x),
                  f=np.where(rng.uniform(size=n) < 0.3, "c", d.f), z=d.z * 2)
    if seed % 2:
        d1.loc[[4, 20], "x"] = np.nan
        d1.loc[[6], "f"] = None
    D1, D0 = XtX.design_matrix(D, d1), XtX.design_matrix(D, d)
    p = D.p
    t1, t0 = _terms(D1), _terms(D0)
    b, B = rng.normal(size=(p, 1)), rng.normal(size=(p, 3))
    W = rng.uniform(size=(n, 2))
    A = rng.normal(size=(p, p))
    V = A @ A.T / p
    s = rng.normal(size=n)
    s_odd = s.copy(); s_odd[[0, 5]] = [np.inf, np.nan]; s_odd[7] = 0.0
    bi = b.copy(); bi[1] = np.inf
    grp = (np.arange(n) % 3 + 1).astype(np.int32)
    for s1, s2 in [(None, -np.ones(n)), (s, -s), (s_odd, -np.ones(n)), (None, s_odd), (None, None)]:
        for T in (1, 4):
            cases = [(_MULT, b), (_MULT, B), (_MULT, bi), (_CROSSPROD, np.asfortranarray(W)),
                     (_GRAM, W[:, 0].copy()), (_GRAM, None), (_QUAD, np.asfortranarray(V)),
                     (_FINITE, None), (_DENSE, None), (_RESPONSE, np.asfortranarray(W))]
            for op, X in cases:
                a, r = rows_both(op, n, p, t1, t0, X, s1, s2, T=T)
                same_bits(a, r)
            a, r = rows_both(_CROSSPROD, n, p, t1, t0, np.asfortranarray(W), s1, s2, grp, 3, T)
            same_bits(a, r)
