"""gram_diagonal() (xtx#aj6q): dense oracles, the edge cases of
TODO-improvements (signed weights, scaled and combined designs, duplicated rows, empty levels, zero columns,
overflow, non-finite values), remote designs. The random representations are in test_differential.py."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from _sums import assert_diagonal

import XtX
from XtX import gram_diagonal


def mm(A, B):
    """A @ B without BLAS (0 * Inf must give NaN, as in the dense matrix)."""
    with np.errstate(all="ignore"):
        return (np.asarray(A, float)[:, :, None] * np.asarray(B, float)[None, :, :]).sum(axis=1)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n = 120
    return pd.DataFrame({
        "x": np.round(rng.normal(size=n), 3), "z": np.round(rng.uniform(0.5, 3, n), 3),
        "f": pd.Categorical(rng.choice(["a", "b", "c"], n), categories=["a", "b", "c", "d"]),
        "g": rng.choice(["u", "v", "w"], n), "w": np.round(rng.normal(size=n), 3)})


@pytest.fixture(scope="module")
def designs(data):
    D1 = design_matrix("~ x * f", data)
    D2 = design_matrix("~ z + C(g, Sum) + x:g", data)
    rng = np.random.default_rng(1)
    V = np.round(rng.normal(size=(D1.p, D2.p)), 3)
    return D1, D2, np.asarray(D1), np.asarray(D2), V


def test_gram_diagonal(data, designs):
    D1, _, X1, _, _ = designs
    w = data.w.to_numpy()  # (signed)
    np.testing.assert_allclose(gram_diagonal(D1, weights=w), np.diag(D1.crossprod(weights=w)), rtol=1e-12,
                               atol=1e-12)
    np.testing.assert_allclose(gram_diagonal(D1, weights=-w), -gram_diagonal(D1, weights=w))
    j = D1.columns.index
    out = gram_diagonal(D1, weights=w)
    assert out[j("f[T.d]")] == 0.0  # (an unused level)
    np.testing.assert_array_equal(gram_diagonal(D1, weights=np.zeros(D1.n)), np.zeros(D1.p))
    # weighted counts by level; a numeric variable times an indicator: weighted squares by level
    f = data.f.to_numpy()
    np.testing.assert_allclose(out[j("f[T.b]")], w[f == "b"].sum())
    np.testing.assert_allclose(out[j("x:f[T.b]")], (w * data.x.to_numpy()**2)[f == "b"].sum())
    # dense contrasts: the squares of their values
    D3 = design_matrix("~ C(g, Helmert)", data)
    np.testing.assert_allclose(gram_diagonal(D3, weights=w), (w[:, None] * np.asarray(D3)**2).sum(0), rtol=1e-12,
                               atol=1e-12)
    with pytest.raises(ValueError):
        gram_diagonal(D1, weights=w[1:])


def test_gram_diagonal_representations(data, designs):
    D1, _, X1, _, _ = designs
    w = data.w.to_numpy()
    s = np.round(np.random.default_rng(3).uniform(-2, 2, D1.n), 2)
    ref = lambda X, ww=w: (ww[:, None] * X**2).sum(0)  # noqa: E731
    J = design_matrix(D1, data.assign(x=data.x + 1)) - D1
    XJ = np.asarray(J)
    np.testing.assert_allclose(gram_diagonal(s * J, weights=w), ref(s[:, None] * XJ), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gram_diagonal(X1, weights=w), ref(X1), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(gram_diagonal(D1[np.zeros(0, dtype=int)]), np.zeros(D1.p))


def test_gram_diagonal_scaled_interactions(data):
    D = design_matrix("~ C(g, Sum) * (x + I(z**2)) + x:f", data)
    w = data.w.to_numpy()
    s = np.round(np.random.default_rng(7).uniform(-2, 2, D.n), 2)
    S = s * D
    expected = (w[:, None] * (s[:, None] * np.asarray(D))**2).sum(0)
    np.testing.assert_allclose(gram_diagonal(S, weights=w), expected, rtol=1e-12, atol=1e-12)
    cols = [1, 0, 1]
    np.testing.assert_allclose(gram_diagonal(S[:, cols], weights=w), expected[cols], rtol=1e-12, atol=1e-12)


def test_gram_diagonal_with_signed_cancellation():
    f = pd.Categorical(["b", "b", "b", "a"], categories=["a", "b"])
    D = design_matrix("~ x * f", pd.DataFrame({"x": [1., 1., 1., 3.], "f": f}))
    w = np.array([2.**60, 1., -2.**60, 0.])
    for X in (D, np.asarray(D), 2 * D):
        assert_diagonal(gram_diagonal(X, weights=w), np.asarray(X), w)
    # The intercept and the level add up exactly.
    levels = [D.columns.index(k) for k in D.columns if "x" not in k]
    assert len(levels) == 2
    np.testing.assert_array_equal(gram_diagonal(D, weights=w)[levels], [1., 1.])


def test_gram_diagonal_overflow_nonfinite():
    Dv = design_matrix("0 + x", pd.DataFrame({"x": [1e200, 2.0]}))
    np.testing.assert_allclose(gram_diagonal(Dv, weights=[1e-300, 1.0]), [1e100 + 4])
    np.testing.assert_array_equal(gram_diagonal(Dv, weights=[0.0, 1.0]), [4.0])
    with np.errstate(over="ignore"):
        np.testing.assert_array_equal(gram_diagonal(Dv), [np.inf])
    np.testing.assert_array_equal(gram_diagonal(Dv, weights=[-1.0, 1.0]), [-np.inf])
    Dn = design_matrix("~ x + f", pd.DataFrame({"x": [np.inf, 1.0, 2.0], "f": ["a", "b", "a"]}),
                           na_action="ignore")
    Xn = np.asarray(Dn)
    for wn in ([0.0, 1, 1], [1.0, np.inf, 1], [1.0, np.nan, 1]):
        wn = np.array(wn)
        with np.errstate(all="ignore"):
            ref = (Xn * (wn[:, None] * Xn)).sum(0)
        np.testing.assert_array_equal(gram_diagonal(Dn, weights=wn), ref)
        np.testing.assert_array_equal(gram_diagonal(Xn, weights=wn), ref)


def test_gram_diagonal_threads():
    from XtX import _core

    rng = np.random.default_rng(5)
    n = 400  # scheduling scale lowered to 64 rows (8192 by default)
    d = pd.DataFrame({"x": rng.normal(size=n), "f": rng.choice(list("abcdefghijklmnop"), n)})
    G = design_matrix("~ x * f", d)
    w = rng.uniform(size=n)
    old = XtX.options()["threads"]
    old_chunk = _core.min_chunk_rows(64)
    try:
        XtX.options(threads=1)
        g1 = gram_diagonal(G, weights=w)
        XtX.options(threads=4)
        np.testing.assert_allclose(gram_diagonal(G, weights=w), g1, rtol=1e-13)
    finally:
        XtX.options(threads=old)
        _core.min_chunk_rows(old_chunk)


# ---------------------------------------------------------------------------
# Remote designs
# ---------------------------------------------------------------------------

def test_remote(data, designs):
    duckdb = pytest.importorskip("duckdb")
    D1, D2, X1, _, _ = designs
    d = data.assign(id=np.arange(len(data)), w2=np.abs(data.w), f=data.f.astype(str))
    con = duckdb.connect()
    try:
        con.register("__t", d)
        con.execute("CREATE TABLE d AS SELECT * FROM __t")
        con.unregister("__t")
        w = d.w.to_numpy()
        R1 = design_matrix("~ x * f", con, table="d")
        M1 = design_matrix("~ x * f", d)
        Xm = np.asarray(M1)
        assert R1.columns == M1.columns
        np.testing.assert_allclose(gram_diagonal(R1), (Xm**2).sum(0), rtol=1e-12)
        np.testing.assert_allclose(gram_diagonal(R1, weights="w"), (w[:, None] * Xm**2).sum(0), rtol=1e-12,
                                   atol=1e-12)
        np.testing.assert_allclose(gram_diagonal(R1, weights="w * 2"), (2 * w[:, None] * Xm**2).sum(0),
                                   rtol=1e-12, atol=1e-12)
        S = R1.column("w2") * R1
        np.testing.assert_allclose(gram_diagonal(S, weights="w"), (w[:, None] * (np.abs(w)[:, None] * Xm)**2).sum(0),
                                   rtol=1e-12, atol=1e-12)
        R3 = design_matrix("~ x * g + z", con, table="d")
        X3 = np.asarray(design_matrix("~ x * g + z", d))
        np.testing.assert_allclose(gram_diagonal(R3, weights=R3.column("w")), (w[:, None] * X3**2).sum(0),
                                   rtol=1e-12, atol=1e-12)
    finally:
        con.close()


@pytest.mark.parametrize("values", [[2.5], [2.5, -1.0], [1.0], [0.0]])
@pytest.mark.parametrize("formula", ["~ 0 + x + {}", "~ 0 + {} + f", "~ 0 + {}:x + f"])
def test_contrast_of_one_level(formula, values):
    """A factor with one level is a numeric column, whose value is that of its contrast."""
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"x": rng.normal(size=20), "g": "a", "f": rng.choice(list("uvw"), 20)})
    coding = "C(g, contr.custom({" + ", ".join(f"'k{i}': [{v}]" for i, v in enumerate(values)) + "}))"
    D = design_matrix(formula.format(coding), d)
    X = np.asarray(D)
    V = rng.normal(size=(X.shape[1],) * 2)
    V = V @ V.T
    np.testing.assert_allclose(XtX.quadratic_diagonal(D, V), np.einsum("ij,jk,ik->i", X, V, X), rtol=1e-12)


def test_gram_diagonal_does_not_copy_the_columns():
    """The core squares the values as it reads them: no second design."""
    import tracemalloc

    n = 200_000
    D = design_matrix("~ " + " + ".join("abcdef"), pd.DataFrame(np.random.default_rng(1).normal(size=(n, 6)),
                                                                columns=list("abcdef")))
    want = (np.asarray(D) ** 2).sum(axis=0)
    gram_diagonal(D)
    tracemalloc.start()
    got = gram_diagonal(D)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert peak < 100_000


@pytest.mark.parametrize("p", [1, 2, 7, 40])
@pytest.mark.parametrize("n", [1, 5, 3000])
def test_quadratic_diagonal_dense(n, p):
    r = np.random.default_rng(n * p)
    X, A, s = r.normal(size=(n, p)), r.normal(size=(p, p)), r.normal(size=n)
    for V in (A @ A.T, A):  # (also not symmetric)
        for x, z in ((X, X), (np.asfortranarray(X), X), (XtX.from_array(X), X), (s * XtX.from_array(X), s[:, None] * X)):
            scale = np.sum((np.abs(z) @ np.abs(V)) * np.abs(z), axis=1) + 1e-300
            assert np.max(np.abs(XtX.quadratic_diagonal(x, V) - np.sum((z @ V) * z, axis=1)) / scale) < 1e-14


def test_quadratic_diagonal_dense_out_of_bounds():
    X = np.asfortranarray(np.random.default_rng(1).normal(size=(50, 3)))
    X[2, 0], X[3, 1] = np.nan, np.inf
    V = np.eye(3) + 0.1
    with np.errstate(invalid="ignore"):
        want = np.sum((X @ V) * X, axis=1)
        for x in (X, XtX.from_array(X)):
            np.testing.assert_allclose(XtX.quadratic_diagonal(x, V), want, rtol=1e-13)
    Z = 1e200 * X[4:]
    np.testing.assert_allclose(XtX.quadratic_diagonal(Z, 1e-300 * V), np.sum((Z @ (1e-300 * V)) * Z, axis=1), rtol=1e-13)
