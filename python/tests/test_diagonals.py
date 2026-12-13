"""bilinear_diagonal() (xtx#2yxj): dense oracles, the edge cases of TODO-improvements (scaled and combined designs,
column subsets, duplicated rows, empty levels, overflow, non-finite values), remote designs. The random representations are in test_differential.py."""

import numpy as np
import pandas as pd
import pytest

import XtX


def mm(A, B):
    """A @ B without BLAS (0 * Inf must give NaN, as in the dense matrix)."""
    with np.errstate(all="ignore"):
        return (np.asarray(A, float)[:, :, None] * np.asarray(B, float)[None, :, :]).sum(axis=1)


def bil(X, V, Y):
    with np.errstate(all="ignore"):
        return (mm(X, V) * Y).sum(1)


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
    D1 = XtX.design_matrix("~ x * f", data)
    D2 = XtX.design_matrix("~ z + C(g, Sum) + x:g", data)
    rng = np.random.default_rng(1)
    V = np.round(rng.normal(size=(D1.p, D2.p)), 3)
    return D1, D2, np.asarray(D1), np.asarray(D2), V


# ---------------------------------------------------------------------------
# bilinear_diagonal()
# ---------------------------------------------------------------------------

def test_bilinear_hand_computed():
    d = pd.DataFrame({"a": [1.0, 3.0], "b": [2.0, 4.0], "u": [1.0, 0.0], "v": [0.0, 1.0], "k": [1.0, 1.0]})
    X = XtX.design_matrix("0 + a + b", d)
    Y = XtX.design_matrix("0 + u + v + k", d)
    V = np.arange(1.0, 7.0).reshape(2, 3)
    np.testing.assert_array_equal(XtX.bilinear_diagonal(X, V, Y), [24.0, 59.0])
    np.testing.assert_array_equal(XtX.bilinear_diagonal(Y, V.T, X), [24.0, 59.0])
    with pytest.raises(ValueError, match="2 x 3"):
        XtX.bilinear_diagonal(X, V.T, Y)


def test_bilinear_rectangular(designs):
    D1, D2, X1, X2, V = designs
    ref = bil(X1, V, X2)
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1, V, D2), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(D2, V.T, D1), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(X1, V, D2), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1, V, X2), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(X1, V, X2), ref, rtol=1e-12, atol=1e-12)


def test_bilinear_quadratic_identity_and_polarization(data, designs):
    D1 = designs[0]
    rng = np.random.default_rng(2)
    V1 = np.round(rng.normal(size=(D1.p, D1.p)), 3)
    np.testing.assert_array_equal(XtX.bilinear_diagonal(D1, V1, D1), XtX.quadratic_diagonal(D1, V1))
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1, V1, XtX.design_matrix("~ x * f", data)),
                               XtX.quadratic_diagonal(D1, V1), rtol=1e-12, atol=1e-12)
    D0 = D1.with_data(data.assign(x=data.x * 2))
    S = V1.T @ V1
    pol = (XtX.quadratic_diagonal(D1 + D0, S) - XtX.quadratic_diagonal(D1 - D0, S)) / 4
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1, S, D0), pol, rtol=1e-9, atol=1e-9)


def test_bilinear_representations(data, designs):
    D1, D2, X1, X2, V = designs
    n = D1.n
    s = np.round(np.random.default_rng(3).uniform(-2, 2, n), 2)
    ref = bil(X1, V, X2)
    np.testing.assert_allclose(XtX.bilinear_diagonal(s * D1, V, D2), s * ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1, V, s * D2), s * ref, rtol=1e-12, atol=1e-12)
    J = D1.with_data(data.assign(x=data.x + 1)) - D1
    XJ = np.asarray(J)
    np.testing.assert_allclose(XtX.bilinear_diagonal(J, V, D2), bil(XJ, V, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(D2, V.T, 2 * J), 2 * bil(XJ, V, X2), rtol=1e-12, atol=1e-12)
    cols = [1, 4, 4]
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1[:, cols], V[cols], D2), bil(X1[:, cols], V[cols], X2),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1[:, cols], V[cols][:, :3], D2[:, :3]),
                               bil(X1[:, cols], V[cols][:, :3], X2[:, :3]), rtol=1e-12, atol=1e-12)
    rows = np.array([0, 0, 4, 1, 4])
    np.testing.assert_allclose(XtX.bilinear_diagonal(D1[rows], V, D2[rows]), ref[rows], rtol=1e-12, atol=1e-12)
    assert np.all(X1[:, D1.columns.index("f[T.d]")] == 0)  # (an unused level: a zero column)


def test_bilinear_errors(data, designs):
    D1, D2, _, _, V = designs
    with pytest.raises(ValueError, match="same rows"):
        XtX.bilinear_diagonal(D1, V, D2[:10])
    with pytest.raises(ValueError):
        XtX.bilinear_diagonal(D1, V[:, 1:], D2)
    Vb = V.copy()
    Vb[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        XtX.bilinear_diagonal(D1, Vb, D2)
    # the same number of rows, but other rows of the data
    D3 = XtX.design_matrix("~ z", data.iloc[::-1])
    with pytest.raises(ValueError, match="row"):
        XtX.bilinear_diagonal(D1, np.zeros((D1.p, D3.p)), D3)


def test_bilinear_nonfinite():
    d = pd.DataFrame({"x": [1.0, np.inf, np.nan, 2.0, -np.inf], "f": ["a", "b", "a", "b", "b"],
                      "z": [1.0, 0.0, 2.0, 0.0, 3.0]})
    E1 = XtX.design_matrix("~ x * f", d, na_action="ignore")
    E2 = XtX.design_matrix("~ z + f", d, na_action="ignore")
    X1, X2 = np.asarray(E1), np.asarray(E2)
    V = np.array([[1.0, 0, 2], [0, -1, 1], [0, 3, 0], [1, 1, -2]])
    np.testing.assert_array_equal(XtX.bilinear_diagonal(E1, V, E2), bil(X1, V, X2))
    np.testing.assert_array_equal(XtX.bilinear_diagonal(E2, V.T, E1), bil(X2, V.T, X1))
    # products that overflow: every column of both rows, as the dense product
    d = pd.DataFrame({"x": [1e300, 1.0], "z": [0.0, 1.0]})
    B1, B2 = XtX.design_matrix("~ x", d), XtX.design_matrix("~ z", d)
    Vb = np.array([[0.0, 1.0], [10.0, 0.0]])
    np.testing.assert_array_equal(XtX.bilinear_diagonal(B1, Vb, B2), bil(np.asarray(B1), Vb, np.asarray(B2)))


def test_bilinear_threads():
    rng = np.random.default_rng(4)
    n = 30000
    d = pd.DataFrame({"x": rng.normal(size=n), "f": rng.choice(list("abcdefghijklmnop"), n), "z": rng.uniform(size=n)})
    G1, G2 = XtX.design_matrix("~ x * f", d), XtX.design_matrix("~ z + f", d)
    V = rng.normal(size=(G1.p, G2.p))
    old = XtX.threads()
    try:
        XtX.threads(1)
        b1 = XtX.bilinear_diagonal(G1, V, G2)
        XtX.threads(4)
        np.testing.assert_array_equal(XtX.bilinear_diagonal(G1, V, G2), b1)
    finally:
        XtX.threads(old)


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
        R1 = XtX.design_matrix("~ x * f", con, table="d")
        M1 = XtX.design_matrix("~ x * f", d)
        Xm = np.asarray(M1)
        assert R1.columns == M1.columns
        V = np.round(np.random.default_rng(6).normal(size=(R1.p, R1.p)), 3)
        b = XtX.bilinear_diagonal(R1, V, R1.column("w") * R1)
        fr = b.to_frame(keep="id").set_index("id").loc[d.id]
        np.testing.assert_allclose(fr[".bilinear"].to_numpy(), bil(Xm, V, w[:, None] * Xm), rtol=1e-10, atol=1e-10)
        R2 = XtX.design_matrix("~ z", con, table="d")
        with pytest.raises(NotImplementedError, match="same remote design"):
            XtX.bilinear_diagonal(R1, np.ones((R1.p, R2.p)), R2)
        with pytest.raises(NotImplementedError, match="same remote design"):
            XtX.bilinear_diagonal(R1, np.ones((R1.p, M1.p)), M1)
    finally:
        con.close()
