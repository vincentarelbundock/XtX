"""gram_operator(): products, diagonals and preconditioners against the dense Gram matrix."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from _roundoff import assert_within_roundoff

import XtX

N = 6000


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4321)
    i = np.arange(N)
    return pd.DataFrame({
        "a": pd.Categorical.from_codes(i // 10 % 5, list("pqrst")), "b": pd.Categorical.from_codes(i // 50 % 3, list("uvw")),
        "g": pd.Categorical.from_codes(i // 150 % 4, list("klmn")), "x": rng.normal(2, 1, N), "z": rng.normal(size=N),
        "s": rng.uniform(size=N), "t": rng.normal(size=N), "y": rng.normal(size=N),
        "w": np.where(i % 7, rng.uniform(size=N), 0), "flag": i % 11 < 4})


CELLS = ["~ a + b", "~ a + b + g", "~ a + b + x", "~ a*x + b", "~ a*b", "~ b*a*x", "~ x*(a + b)", "~ x*(b + g + a)",
         "~ g*b*a", "~ g*x*b*a", "~ a*b + g*x"]
# designs whose preconditioner is the exact inverse: one factorial, with every numeric variable crossed or shared
EXACT = ["~ a*(x + z) + s + t", "~ (x + z)*a*b + s", "~ b*poly(x, 2)*a", "~ a*b + x + z", "~ a*(x*z) + s", "~ a*b*g*(x + z)",
         "~ a*b*poly(z, 3) + s", "~ a*(poly(x, 2)*poly(z, 3))", "~ a*C(flag)*x"]


def _dense(D, w, ridge=0.0):
    X = np.asarray(D)
    return X.T @ (w[:, None] * X) + np.diag(np.broadcast_to(ridge, X.shape[1]))


def _is_inner_product(A, rng):
    """Is the preconditioner symmetric and positive, as conjugate gradients need?"""
    u, v = rng.normal(size=(2, A.shape[0]))
    np.testing.assert_allclose(u @ A.precondition(v), v @ A.precondition(u), rtol=1e-7, atol=1e-9)
    assert v @ A.precondition(v) > 0


@pytest.mark.parametrize("formula", CELLS)
def test_cells(data, formula):
    rng = np.random.default_rng(0)
    D, w, y = design_matrix(formula, data), data["w"].to_numpy(), data["y"].to_numpy()
    v = rng.normal(size=(D.p, 2))
    for ridge in (0.0, rng.uniform(0.1, 0.5, D.p)):
        H = _dense(D, w, ridge)
        A = XtX.gram_operator(D, weights=w, ridge=ridge, rhs=y)
        assert A.compact and A.cells in (15, 60) and A.shape == (D.p, D.p)
        np.testing.assert_allclose(A.diagonal, np.diag(H), rtol=1e-10)
        np.testing.assert_allclose(A.transpose, np.asarray(D).T @ y, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(A.mult(v), H @ v, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(A.mult(v[:, 0]), H @ v[:, 0], rtol=1e-8, atol=1e-8)
        J = XtX.gram_operator(D, weights=w, ridge=ridge, blocks=False)
        np.testing.assert_allclose(J.precondition(v), v / np.diag(H)[:, None], rtol=1e-10)
        _is_inner_product(A, rng)
        if np.ndim(ridge) == 0 and D.p == A.cells * (2 if "x" in formula else 1):
            np.testing.assert_allclose(A.precondition(v), np.linalg.solve(H, v), rtol=1e-6)


@pytest.mark.parametrize("formula", EXACT)
def test_exact_preconditioner(data, formula):
    rng = np.random.default_rng(1)
    D, w, y = design_matrix(formula, data), data["w"].to_numpy(), data[["y", "t"]].to_numpy()
    v = rng.normal(size=D.p)
    H = _dense(D, w)
    A = XtX.gram_operator(D, weights=w, rhs=y)
    assert A.compact
    np.testing.assert_allclose(A.mult(v), H @ v, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(A.transpose, np.asarray(D).T @ y, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(A.precondition(v), np.linalg.solve(H, v), rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(A.mult(A.precondition(v)), v, rtol=1e-6, atol=1e-6)
    pen = rng.uniform(size=D.p)
    B = XtX.gram_operator(D, weights=w, ridge=pen)
    np.testing.assert_allclose(B.mult(v), H @ v + pen * v, rtol=1e-8, atol=1e-7)
    _is_inner_product(B, rng)
    if "b" not in formula and "flag" not in formula:  # (one factor: a penalty keeps it exact)
        np.testing.assert_allclose(B.precondition(v), np.linalg.solve(H + np.diag(pen), v), rtol=1e-7)
    else:  # (a penalty on crossed factors: the diagonal and the blocks)
        J = XtX.gram_operator(np.ones(N) * D, weights=w, ridge=pen)
        assert not J.compact
        np.testing.assert_allclose(B.precondition(v), J.precondition(v), rtol=1e-9)


def test_contrasts_of_full_rank_only():
    """Every factor needs its main effect and a reference level: otherwise, the rows."""
    d = pd.DataFrame({"a": list("uvw") * 200, "b": list("kl") * 300, "x": np.arange(600.0) % 13})
    v = np.arange(1.0, 13)
    for f in ("~ x + x:a", "~ a + a:b", "~ b*x + a:x"):
        D = design_matrix(f, d)
        A = XtX.gram_operator(D)
        assert not A.compact
        np.testing.assert_allclose(A.mult(v[:D.p]), _dense(D, np.ones(600)) @ v[:D.p], rtol=1e-10)


@pytest.mark.parametrize("change", ["missing cell", "constant", "collinear", "no information", "none"])
@pytest.mark.parametrize("formula", ["~ x*a*b", "~ a*b*x + a*z + s", "~ a*b*(x + z) + s", "~ (a + b)*(x + z) + s"])
def test_degenerate_designs(data, formula, change):
    rng = np.random.default_rng(2)
    d = {"missing cell": data[(data.a != "p") | (data.b != "u")], "constant": data.assign(x=1.0),
         "collinear": data.assign(z=data.x), "no information": data, "none": data}[change]
    w = np.where(d.b == "w", 0.0, d.w) if change == "no information" else d.w.to_numpy()
    D = design_matrix(formula, d)
    A = XtX.gram_operator(D, weights=w)
    v = rng.normal(size=D.p)
    np.testing.assert_allclose(A.mult(v), _dense(D, w) @ v, rtol=1e-8, atol=1e-7)
    assert np.all(np.isfinite(A.precondition(v))) and v @ A.precondition(v) > 0


def test_rows(data):
    """Designs without a compact form, and signed weights."""
    rng = np.random.default_rng(3)
    d = data[:400]
    D = design_matrix("~ x*a + b", d)
    s = d["s"].to_numpy()
    S = design_matrix("~ C(a, contr.sum)*x + b", d)
    X = np.asarray(D)
    dense = [s * D, D - s * D, (D - s * D) * s, D[:, [0, 2, 6]], X, XtX.from_array(X), design_matrix("~ x + z", d), S,
             design_matrix("~ 0 + a", d), design_matrix("~ x:a", d)]
    for x in dense:
        for w in (None, s, s - 0.6):
            M = np.asarray(x)
            H, pen = _dense(x, np.ones(400) if w is None else w, np.arange(M.shape[1]) / 3), np.arange(M.shape[1]) / 3
            A = XtX.gram_operator(x, weights=w, ridge=pen, rhs=s)
            assert not A.compact and A.cells is None
            v = rng.normal(size=(M.shape[1], 3))
            np.testing.assert_allclose(A.mult(v), H @ v, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(A.diagonal, np.diag(H), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(A.transpose, M.T @ s, rtol=1e-9, atol=1e-9)
            if w is not None and w.min() < 0:
                with pytest.raises(ValueError, match="non-negative weights"):
                    A.precondition(v)
            elif np.linalg.matrix_rank(H) == len(H):
                _is_inner_product(A, rng)


def test_sums_that_overflow():
    """With signed weights, a sum by cell can overflow when the diagonal does not: the products read the rows."""
    s = np.tile([1.0, -1.0], 200)
    D = design_matrix("~ z * g", pd.DataFrame({"z": s, "g": np.repeat(["a", "b"], 200)}))
    A = XtX.gram_operator(D, weights=1e307 * s)
    assert not A.compact and np.all(A.diagonal == 0)
    assert XtX.gram_operator(D, weights=1e300 * s).compact


def test_reweighting_preserves_existing_operators(data):
    D, w = design_matrix("~ a*b*x", data), data["w"].to_numpy()
    A = XtX.gram_operator(D, weights=w)
    v = np.arange(float(D.p))
    before = A.mult(v)
    B = XtX.gram_operator(D, weights=2 * w)
    M = np.asarray(D)
    expected = M.T @ (w * (M @ v))
    magnitude = abs(M).T @ (abs(w) * (abs(M) @ abs(v)))
    assert_within_roundoff(before, expected, magnitude, sum(M.shape))
    assert_within_roundoff(B.mult(v), 2 * expected, 2 * magnitude, sum(M.shape))
    np.testing.assert_array_equal(A.mult(v), before)
    # the operator has its own copy of the weights
    s = w.copy()
    C = XtX.gram_operator(np.asarray(D), weights=s)
    s[:] = 0
    assert_within_roundoff(C.mult(v), expected, magnitude, sum(M.shape))


def _wide(formula="~ a + b", n=30_000, na=300, nb=200, seed=5):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "a": pd.Categorical.from_codes(np.r_[:na, rng.integers(0, na, n - na)], [f"a{i:03}" for i in range(na)]),
        "b": pd.Categorical.from_codes(np.r_[:nb, rng.integers(0, nb, n - nb)], [f"b{i:03}" for i in range(nb)]),
        "c": rng.choice(list("xyz"), n), "x": rng.normal(size=n), "z": rng.normal(size=n)}), rng


@pytest.mark.parametrize("formula, na, nb", [
    ("~ a + b", 100, 80), ("~ a*x + b", 90, 40), ("~ (a + b)*x + z", 50, 60), ("~ a + b + c", 100, 80), ("~ a*(x + z) + b", 60, 40),
    ("~ a + b + c*x", 100, 60)])
def test_pairs(formula, na, nb):
    d, rng = _wide(na=na, nb=nb)
    # (four factors: more cells than the rows allow, but few pairs)
    d["e"] = rng.integers(0, 30, len(d)).astype(str)
    d["h"] = rng.integers(0, 30, len(d)).astype(str)
    D = design_matrix(formula + " + e + h", d)
    y = rng.normal(size=len(d))
    for w in (None, rng.uniform(size=len(d)), rng.normal(size=len(d))):
        A = XtX.gram_operator(D, weights=w, ridge=0.5, rhs=y)
        assert A.compact and A.cells is None
        H = _dense(D, np.ones(len(d)) if w is None else w, 0.5)
        v = rng.normal(size=(D.p, 2))
        np.testing.assert_allclose(A.mult(v), H @ v, rtol=1e-8, atol=1e-7)
        np.testing.assert_allclose(A.diagonal, np.diag(H), rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(A.transpose, np.asarray(D).T @ y, rtol=1e-8, atol=1e-7)
        if w is None or w.min() >= 0:
            _is_inner_product(A, rng)


def test_many_potential_cells():
    # few of the possible combinations are observed: the cells are found by hashing
    rng = np.random.default_rng(6)
    i = np.arange(200).repeat(20)
    d = pd.DataFrame({"a": pd.Categorical(i), "b": pd.Categorical(i), "x": rng.normal(size=4000)})
    D = design_matrix("~ a + b + x", d)
    v = rng.normal(size=D.p)
    A = XtX.gram_operator(D)
    assert A.cells == 200
    np.testing.assert_allclose(A.mult(v), _dense(D, np.ones(4000)) @ v, rtol=1e-8, atol=1e-8)
    # as many combinations as rows: the rows
    grid = pd.MultiIndex.from_product([range(20), range(30)], names=["a", "b"]).to_frame(index=False).astype("category")
    assert not XtX.gram_operator(design_matrix("~ a + b", grid)).compact


def test_conjugate_gradients(data):
    from scipy.sparse.linalg import LinearOperator, cg

    D, w, y = design_matrix("~ a*x + b + g + z", data), data["w"].to_numpy(), data["y"].to_numpy()
    A = XtX.gram_operator(D, weights=w, rhs=w * y)
    op, pc = LinearOperator(A.shape, matvec=A.mult), LinearOperator(A.shape, matvec=A.precondition)
    steps = []
    b, info = cg(op, A.transpose, rtol=1e-12, M=pc, callback=steps.append)
    assert info == 0 and len(steps) < D.p
    np.testing.assert_allclose(b, np.linalg.solve(_dense(D, w), A.transpose), rtol=1e-6, atol=1e-9)


def test_blocks(data):
    """Without cells: the inverse for a variable and its products with the indicators of a factor."""
    d = data[:60]
    D = design_matrix("~ x*a + C(b, contr.sum)", d)
    A = XtX.gram_operator(D, ridge=0.1)
    assert not A.compact
    H, P = _dense(D, np.ones(60), 0.1), A.precondition(np.eye(D.p))
    j = [i for i, nm in enumerate(D.columns) if nm.startswith("x")]
    k = H[np.ix_(j, j)]
    k[1:, 1:] = np.diag(np.diag(k)[1:])
    np.testing.assert_allclose(P[np.ix_(j, j)], np.linalg.inv(k), rtol=1e-10)
    # row scales keep the blocks
    s = d["w"].to_numpy() + 0.5
    np.testing.assert_allclose(XtX.gram_operator(s * D, ridge=0.1).precondition(np.eye(D.p)),
                               XtX.gram_operator(D, weights=s**2, ridge=0.1).precondition(np.eye(D.p)), atol=1e-12)
    for f in ("~ C(a, contr.sum)", "~ 0 + a"):
        A = XtX.gram_operator(design_matrix(f, d))
        np.testing.assert_allclose(A.precondition(np.eye(A.shape[0])), np.diag(1 / A.diagonal))


def test_arguments(data):
    D = design_matrix("~ x + a", data[:50])
    A = XtX.gram_operator(D)
    for bad in (np.zeros(3), np.full(D.p, np.inf), "a", np.zeros((D.p, 1, 1))):
        with pytest.raises(ValueError):
            A.mult(bad)
    for kw in ({"weights": np.ones(3)}, {"weights": np.full(50, np.nan)}, {"ridge": -1}, {"ridge": [1, 2]}, {"rhs": np.ones(3)}):
        with pytest.raises(ValueError):
            XtX.gram_operator(D, **kw)
    with pytest.raises(TypeError):
        XtX.gram_operator(D, blocks=None)
    with pytest.raises(TypeError):
        XtX.gram_operator(D, np.ones(50))
    with pytest.raises(ValueError, match="finite design"):
        XtX.gram_operator(D[:0])
    with pytest.raises(ValueError, match="finite design"):
        XtX.gram_operator(np.array([[1.0, np.nan]]))


def test_alongside_other_products(data):
    D = design_matrix("~ x + a", data)[:, [0, 1, 2]]
    v = np.arange(3.0)
    want = XtX.gram_operator(D, ridge=1.0)
    A = XtX.gram_operator(D, ridge=1.0)
    out = dict(a=A.mult(v), b=A.precondition(v))
    np.testing.assert_array_equal(out["a"], want.mult(v))
    np.testing.assert_array_equal(out["b"], want.precondition(v))


def test_operator_of_scipy(data):
    from scipy.sparse.linalg import LinearOperator, aslinearoperator, cg

    D = design_matrix("~ x + a", data)
    b = D.T @ np.arange(D.n, dtype=float)
    A = XtX.gram_operator(D, ridge=1.0)
    G = D.crossprod() + np.eye(D.p)
    np.testing.assert_allclose(A @ b, G @ b)
    np.testing.assert_allclose(aslinearoperator(A).rmatvec(b), G @ b)
    x, info = cg(A, b, rtol=1e-12, M=LinearOperator(A.shape, A.precondition))
    assert info == 0
    np.testing.assert_allclose(x, np.linalg.solve(G, b), rtol=1e-6)


@pytest.mark.parametrize("formula,n,cells", [("~ a + b", 2400, None), ("~ a * b", 1700, 1200)])
def test_repeated_gram_plan(formula, n, cells):
    rng = np.random.default_rng(809)
    i = np.arange(n) % 1200
    d = pd.DataFrame({"a": pd.Categorical(i % 40), "b": pd.Categorical(i // 40)})
    D = design_matrix(formula, d)
    X = np.asarray(D)
    v = rng.normal(size=(D.p, 2))
    y = rng.normal(size=n)
    for w in (rng.uniform(size=n), rng.normal(size=n)):
        op = XtX.gram_operator(D, weights=w, ridge=0.1, rhs=y)
        assert op.compact and op.cells == cells
        np.testing.assert_allclose(op.mult(v), X.T @ (w[:, None] * (X @ v)) + 0.1 * v, atol=1e-9)
        np.testing.assert_allclose(op.transpose, X.T @ y, atol=1e-9)
        np.testing.assert_allclose(op.diagonal, w @ (X * X) + 0.1, atol=1e-9)
