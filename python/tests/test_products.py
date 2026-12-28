"""design_products() and row_kernel(): dense oracles for every output, the inputs they need, and their errors."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import design_products, row_kernel

ALGEBRA = ["xb", "eta", "xtx", "xty", "yty", "xtwx", "xtwy", "ytwy", "diag_xtx", "diag_xtwx", "diag_xvxt"]
LOSS = ["value", "gradient", "hessian", "scores", "curvature", "diag_hessian"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(8)
    n = 400
    return pd.DataFrame({
        "y": rng.normal(size=n), "y2": rng.normal(size=n), "x": rng.normal(size=n), "z": rng.uniform(1, 2, n),
        "f": rng.choice(list("abcd"), n), "g": rng.choice(list("uvw"), n), "w": rng.normal(size=n),
        "off": rng.normal(size=n), "by": rng.choice(["q", "p", "r"], n)})


FORMULAS = ["~ x + z", "~ f * x", "~ x + f + g", "~ f * g", "~ 0 + f:g + z"]


def _forms(data):
    """Every kind of design in memory."""
    s = data["z"].to_numpy()
    for formula in FORMULAS:
        D = XtX.design_matrix(formula, data)
        yield formula, D
        yield formula + " scaled", D * s
        yield formula + " columns", D[:, [2, 0, 1]]
    D1 = XtX.design_matrix("~ f * x", data.assign(f=pd.Categorical(["a"] * len(data), categories=list("abcd"))))
    D0 = XtX.design_matrix(D1, data)
    yield "difference", D1 - D0
    yield "scaled difference", (D1 * s - D0) * s
    yield "matrix", np.asarray(D0)
    yield "dense design", XtX.design_matrix(np.asarray(D0))


def _oracle(X, b, y, w, V, off):
    W = np.diag(w)
    return {"xb": X @ b, "eta": X @ b + off, "xtx": X.T @ X, "xty": X.T @ y, "yty": y.T @ y, "xtwx": X.T @ W @ X,
            "xtwy": X.T @ W @ y, "ytwy": y.T @ W @ y, "diag_xtx": np.diag(X.T @ X), "diag_xtwx": np.diag(X.T @ W @ X),
            "diag_xvxt": np.diag(X @ V @ X.T)}


@pytest.mark.parametrize("columns", [["y"], ["y", "y2"]])
def test_products_match_dense(data, columns):
    rng = np.random.default_rng(1)
    y = data[columns[0]].to_numpy() if len(columns) == 1 else data[columns].to_numpy()
    w, off = data["w"].to_numpy(), data["off"].to_numpy()
    for name, D in _forms(data):
        X = np.asarray(D)
        b, V = rng.normal(size=X.shape[1]), rng.normal(size=(X.shape[1],) * 2)
        ref = _oracle(X, b, y, w, V, off)
        out = design_products(D, b, y=y, w=w, V=V, offset=off, outputs=ALGEBRA)
        assert list(out) == ALGEBRA
        inputs = {"b": b, "y": y, "w": w, "V": V, "offset": off}
        for k in ALGEBRA:
            np.testing.assert_allclose(out[k], ref[k], rtol=1e-10, atol=1e-9, err_msg=f"{name}: {k}")
            assert np.shape(out[k]) == np.shape(ref[k])
            use = {"xb": "b", "eta": ["b", "offset"], "xty": "y", "yty": "y", "xtwx": "w", "xtwy": "wy", "ytwy": "wy",
                   "diag_xtwx": "w", "diag_xvxt": "V"}.get(k, [])
            one = design_products(D, **{i: inputs[i] for i in use}, outputs=k)
            np.testing.assert_allclose(one[k], ref[k], rtol=1e-10, atol=1e-9, err_msg=f"{name}: {k} alone")
        for pair in (["xtwx", "xtwy"], ["xtwx", "xtwy", "ytwy"], ["xtwx", "xty"]):
            for k, v in design_products(D, y=y, w=w, outputs=pair).items():
                np.testing.assert_allclose(v, ref[k], rtol=1e-10, atol=1e-9, err_msg=f"{name}: {pair}")


def _scalar_loss(kind, y, w, eta):
    if kind == "gaussian":
        return w * (y - eta)**2 / 2, w * (eta - y), w
    if kind == "logit":
        m = 1 / (1 + np.exp(-eta))
        return w * (np.logaddexp(0, eta) - y * eta), w * (m - y), w * m * (1 - m)
    if kind == "poisson":
        return w * (np.exp(eta) - y * eta), w * (np.exp(eta) - y), w * np.exp(eta)
    r, d = eta - y, 0.7
    inside = np.abs(r) <= d
    return (w * np.where(inside, r**2 / 2, d * (np.abs(r) - d / 2)), w * np.clip(r, -d, d), w * inside)


@pytest.mark.parametrize("kind", ["gaussian", "logit", "poisson", "huber"])
def test_loss_matches_dense(data, kind):
    rng = np.random.default_rng(2)
    y = {"logit": (data.y > 0).astype(float), "poisson": np.round(np.abs(data.y))}.get(kind, data.y).to_numpy()
    w, off = data["z"].to_numpy(), data["off"].to_numpy()
    K = row_kernel(kind, y, weights=w, **({"delta": 0.7} if kind == "huber" else {}))

    def function(eta, rows, order):
        assert order in (0, 1, 2) and len(eta) == len(y[rows])
        value, d1, d2 = _scalar_loss(kind, y[rows], w[rows], eta)
        return {"value": value.sum(), "d1": d1, "d2": d2}

    for name, D in _forms(data):
        X = np.asarray(D)
        b = rng.normal(size=X.shape[1]) / 10
        value, d1, d2 = _scalar_loss(kind, y, w, X @ b + off)
        by = data["by"]
        labels = list(dict.fromkeys(by))
        ref = {"value": value.sum(), "gradient": X.T @ d1, "hessian": X.T @ (d2[:, None] * X), "curvature": d2,
               "diag_hessian": np.diag(X.T @ (d2[:, None] * X)), "eta": X @ b + off,
               "scores": np.array([X[by == g].T @ d1[by == g] for g in labels])}
        z = K(X @ b + off)
        np.testing.assert_allclose(z["value"], ref["value"])
        np.testing.assert_allclose(z["gradient"], d1, atol=1e-12)
        np.testing.assert_allclose(z["hessian"], d2, atol=1e-12)
        for loss in (K, function):
            for outputs in (LOSS + ["eta"], ["value"], ["value", "gradient"], ["value", "gradient", "hessian"],
                            ["hessian"], ["diag_hessian"], ["scores"], ["curvature", "eta"]):
                out = design_products(D, b, loss, offset=off, by=by if "scores" in outputs else None, outputs=outputs)
                assert list(out) == outputs
                for k, v in out.items():
                    np.testing.assert_allclose(v, ref[k], rtol=1e-9, atol=1e-9, err_msg=f"{name}: {k} in {outputs}")
                if "scores" in out:
                    assert list(out["scores"].index) == labels
                    assert list(out["scores"].columns) == list(getattr(D, "columns", [f"x{j}" for j in range(X.shape[1])]))


def test_loss_and_products_together(data):
    D = XtX.design_matrix("~ x + f", data)
    X, y = np.asarray(D), data["y"].to_numpy()
    b, V = np.arange(5.0) / 10, np.eye(5)
    K = row_kernel("gaussian", y)
    out = design_products(D, b, K, y=y, V=V, outputs=["gradient", "xty", "diag_xvxt", "xb", "xtx"])
    np.testing.assert_allclose(out["gradient"], X.T @ (X @ b - y))
    np.testing.assert_allclose(out["xty"], X.T @ y)
    np.testing.assert_allclose(out["diag_xvxt"], (X**2).sum(1))
    np.testing.assert_allclose(out["xtx"], X.T @ X)


def test_function_with_the_variance_of_the_predictor(data):
    D = XtX.design_matrix("~ x + f", data)
    X, b, V = np.asarray(D), np.zeros(5), np.diag(np.arange(1.0, 6))
    q = np.diag(X @ V @ X.T)
    out = design_products(D, b, lambda eta, rows, order, v: {"value": v.sum(), "d1": v}, V=V, outputs=["value", "gradient"])
    np.testing.assert_allclose(out["value"], q.sum())
    np.testing.assert_allclose(out["gradient"], X.T @ q)
    with pytest.raises(ValueError, match="`V` is not used"):
        design_products(D, b, lambda eta, rows, order: {"value": 0}, V=V, outputs="value")


def test_inputs_must_match_outputs(data):
    D = XtX.design_matrix("~ x", data)
    y, w, b, V = data["y"], data["w"], np.zeros(2), np.eye(2)
    K = row_kernel("gaussian", y)
    for kw, message in (
            (dict(outputs="xty"), "needs `y`"), (dict(outputs="xtwx"), "needs `w`"), (dict(outputs="xb"), "needs `b`"),
            (dict(outputs="diag_xvxt"), "needs `V`"), (dict(b=b, outputs="value"), "needs `loss`"),
            (dict(b=b, loss=K, outputs="scores"), "needs `by`"),
            (dict(w=w, outputs="xtx"), "`w` is not used"), (dict(y=y, outputs="xtx"), "`y` is not used"),
            (dict(b=b, outputs="xtx"), "`b` is not used"), (dict(V=V, outputs="xtx"), "`V` is not used"),
            (dict(b=b, offset=y, outputs="xb"), "`offset` is not used"), (dict(b=b, loss=K, outputs="xb"), "`loss` is not used"),
            (dict(outputs="nothing"), "among"), (dict(outputs=["xtx", "xtx"]), "different names"), (dict(outputs=[]), "names"),
            (dict(b=np.zeros(3), outputs="xb"), "length 2"), (dict(w=np.zeros(3), outputs="xtwx"), "length 400"),
            (dict(V=np.eye(3), outputs="diag_xvxt"), "2 x 2"), (dict(b=[np.nan, 0], outputs="xb"), "finite"),
            (dict(b=b, loss=row_kernel("gaussian", [1.0]), outputs="value"), "1 rows")):
        with pytest.raises(ValueError, match=message):
            design_products(D, **kw)
    with pytest.raises(TypeError):
        design_products(D, outputs="value", b=b, loss="gaussian")
    with pytest.raises(TypeError):
        design_products(D)


def test_losses_that_fail(data):
    D, n = XtX.design_matrix("~ x", data), len(data)
    b = np.zeros(2)
    with pytest.raises(FloatingPointError):
        design_products(D, np.array([1e4, 0]), row_kernel("poisson", np.ones(n)), outputs="value")
    with pytest.raises(FloatingPointError):
        design_products(D, b, lambda eta, rows, order: {"value": np.inf}, outputs="value")
    with pytest.raises(FloatingPointError):
        design_products(D, b, lambda eta, rows, order: {"value": 0, "d1": eta * np.nan}, outputs="gradient")
    with pytest.raises(ValueError, match="`d1`"):
        design_products(D, b, lambda eta, rows, order: {"value": 0}, outputs="gradient")
    with pytest.raises(ValueError, match="vector of length"):
        design_products(D, b, lambda eta, rows, order: {"d1": [1.0]}, outputs="gradient")
    with pytest.raises(TypeError, match="dictionary"):
        design_products(D, b, lambda eta, rows, order: 0.0, outputs="value")


def test_rows_that_are_not_finite():
    d = pd.DataFrame({"x": [1.0, np.inf, 3.0], "z": [1.0, 2.0, 4.0]})
    D, V, b = XtX.design_matrix("~ x + z", d), np.eye(3), np.ones(3)
    with np.errstate(invalid="ignore"):
        out = design_products(D, b, V=V, outputs=["xb", "diag_xvxt", "diag_xtx"])
    np.testing.assert_allclose(out["xb"], [3, np.inf, 8])
    np.testing.assert_allclose(out["diag_xvxt"][[0, 2]], [3, 26])
    assert not np.isfinite(out["diag_xvxt"][1])
    np.testing.assert_allclose(out["diag_xtx"], [3, np.inf, 21])
    for k in ("xtx", "value"):
        with pytest.raises(ValueError, match="finite design"):
            design_products(D, **({} if k == "xtx" else {"b": b, "loss": row_kernel("gaussian", d.z)}), outputs=k)
    E = D[np.zeros(0, dtype=int)]
    out = design_products(E, b, V=V, outputs=["xb", "diag_xvxt", "diag_xtx"])
    assert out["xb"].shape == out["diag_xvxt"].shape == (0,)
    np.testing.assert_array_equal(out["diag_xtx"], np.zeros(3))


def test_row_kernel_checks():
    for args, kw, message in (
            (("probit", [1.0]), {}, "`kind`"), (("logit", [2.0]), {}, r"\[0, 1\]"), (("poisson", [-1.0]), {}, "non-negative"),
            (("gaussian", [1.0]), {"weights": [-1.0]}, "non-negative"), (("gaussian", [1.0]), {"weights": [1.0, 2.0]}, "length 1"),
            (("huber", [1.0]), {"delta": 0}, "positive"), (("gaussian", [1.0]), {"delta": 2}, "Huber"),
            (("gaussian", [np.nan]), {}, "finite")):
        with pytest.raises(ValueError, match=message):
            row_kernel(*args, **kw)
    y = np.array([1.0, 2.0])
    K = row_kernel("gaussian", y)
    y[:] = 100
    assert K([1.0, 2.0])["value"] == 0
    with pytest.raises(ValueError, match="length 2"):
        K([1.0])
    # a row of zero weight is skipped, even where its loss overflows
    z = row_kernel("poisson", [1.0, 1.0], weights=[0.0, 1.0])([1e4, 0.0])
    np.testing.assert_allclose([z["value"], *z["gradient"], *z["hessian"]], [1, 0, 0, 0, 1])


def test_remote_products(data):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("d", data)
    R, D = XtX.design_matrix("~ f * x + z", con, table="d"), XtX.design_matrix("~ f * x + z", data)
    rng = np.random.default_rng(4)
    b, V = rng.normal(size=D.p), np.eye(D.p)
    s = data["z"].to_numpy()
    for r, X in ((R, np.asarray(D)), (R * R.column("z"), np.asarray(D) * s[:, None])):
        for y in ("y", ["y", "y2"]):
            ref = _oracle(X, b, data[y].to_numpy(), data["w"].to_numpy(), V, data["off"].to_numpy())
            out = design_products(r, b, y=y, w="w", V=V, offset="off", outputs=ALGEBRA)
            for k, v in out.items():
                v = v.to_numpy() if k in ("xb", "eta", "diag_xvxt") else v
                if k in ("xb", "eta", "diag_xvxt"):  # (the database does not keep the order of the rows)
                    v, ref[k] = np.sort(v.ravel()), np.sort(ref[k])
                np.testing.assert_allclose(v, ref[k], rtol=1e-9, atol=1e-9, err_msg=k)
                assert np.shape(v) == np.shape(ref[k])
    with pytest.raises(NotImplementedError, match="design_reduce"):
        design_products(R, b, row_kernel("gaussian", data["y"]), outputs="value")
