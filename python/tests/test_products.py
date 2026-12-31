"""Compare fused algebra and loss derivatives with dense NumPy and eager evaluation."""

import copy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX import _plan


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
        D = design_matrix(formula, data)
        yield formula, D
        yield formula + " scaled", D * s
        yield formula + " columns", D[:, [2, 0, 1]]
    D1 = design_matrix("~ f * x", data.assign(f=pd.Categorical(["a"] * len(data), categories=list("abcd"))))
    D0 = design_matrix(D1, data)
    yield "difference", D1 - D0
    yield "scaled difference", (D1 * s - D0) * s
    yield "dense design", XtX.from_array(np.asarray(D0))


def _oracle(X, b, y, w, V, off):
    W = np.diag(w)
    return {"xb": X @ b, "eta": X @ b + off, "xtx": X.T @ X, "xty": X.T @ y, "yty": y.T @ y, "xtwx": X.T @ W @ X,
            "xtwy": X.T @ W @ y, "ytwy": y.T @ W @ y, "diag_xtx": np.diag(X.T @ X), "diag_xtwx": np.diag(X.T @ W @ X),
            "diag_xvxt": np.diag(X @ V @ X.T)}


def _products(D, b, y, w, V, off, multiple):
    with XtX.design_fuse() as out:
        if not isinstance(w, XtX.RemoteColumn):
            w = out.input(w)
        wy = w[:, None] * y if multiple else w * y
        xb = D @ b
        out.output(xb=xb, eta=xb + off, xtx=D.crossprod(), xty=D.T @ y, yty=y.T @ y,
                   xtwx=D.T @ (w[:, None] * D), xtwy=D.T @ wy, ytwy=y.T @ wy,
                   diag_xtx=XtX.gram_diagonal(D), diag_xtwx=XtX.gram_diagonal(D, weights=w),
                   diag_xvxt=XtX.quadratic_diagonal(D, V))
    return out


@pytest.mark.parametrize("columns", [["y"], ["y", "y2"]])
def test_products_match_dense(data, columns):
    rng = np.random.default_rng(1)
    y = data[columns[0]].to_numpy() if len(columns) == 1 else data[columns].to_numpy()
    w, off = data["w"].to_numpy(), data["off"].to_numpy()
    for name, D in _forms(data):
        X = np.asarray(D)
        b, V = rng.normal(size=X.shape[1]), rng.normal(size=(X.shape[1],) * 2)
        ref = _oracle(X, b, y, w, V, off)
        out = _products(D, b, y, w, V, off, y.ndim == 2)
        assert list(out) == list(ref)
        for k in ref:
            np.testing.assert_allclose(out[k], ref[k], rtol=1e-10, atol=1e-9, err_msg=f"{name}: {k}")
            assert np.shape(out[k]) == np.shape(ref[k])
        # Request only the two normal equations, with no other consumers.
        with XtX.design_fuse() as pair:
            weights = pair.input(w)
            wy = weights[:, None] * y if y.ndim == 2 else weights * y
            pair.output(xtwx=D.T @ (weights[:, None] * D), xtwy=D.T @ wy)
        for k, v in pair.items():
            np.testing.assert_allclose(v, ref[k], rtol=1e-10, atol=1e-9, err_msg=f"{name}: {k}")


@pytest.mark.parametrize("weighted", [False, True])
def test_paired_graph_execution(data, weighted):
    D = design_matrix("~ f + x", data)
    X, y, Y = np.asarray(D), data.y.to_numpy(), data[["y", "y2"]].to_numpy()
    b, V = np.arange(D.p, dtype=float)[:, None], np.eye(D.p)
    w = data["w"].to_numpy() if weighted else np.ones(D.n)
    with (patch.object(_plan, "_normal_equations", wraps=_plan._normal_equations) as normal,
          patch.object(_plan, "_predict", wraps=_plan._predict) as predict):
        with XtX.design_fuse() as out:
            weights = out.input(w) if weighted else None
            out.output(gram=D.T @ (weights[:, None] * D) if weighted else D.crossprod(),
                       rhs=D.T @ (weights[:, None] * Y if weighted else Y),
                       single=D.T @ (weights * y if weighted else y),
                       fit=D @ b, variance=XtX.quadratic_diagonal(D, V))
        normal.assert_called_once()
        predict.assert_called_once()
    np.testing.assert_allclose(out["gram"], X.T @ (w[:, None] * X), atol=1e-12)
    np.testing.assert_allclose(out["rhs"], X.T @ (w[:, None] * Y), atol=1e-12)
    np.testing.assert_allclose(out["single"], X.T @ (w * y), atol=1e-12)
    np.testing.assert_allclose(out["fit"], X @ b)
    np.testing.assert_allclose(out["variance"], (X**2).sum(axis=1))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n,width", [(400, 1), (400, 2), (400, 64), (16, 2)])
def test_response_gram_requested(data, n, width, weighted):
    D = design_matrix("~ f + x", data.iloc[:n])
    X = np.asarray(D)
    B = np.random.default_rng(6).normal(size=(D.p, width))
    if width == 1:
        B = B[:, 0]
    Y = X @ B
    w = data.w.to_numpy()[:n] if weighted else np.ones(n)
    with XtX.design_fuse() as out:
        z = D @ B
        a = out.input(w) if weighted else None
        az = (a * z if width == 1 else a[:, None] * z) if weighted else z
        out.output(gram=D.T @ (a[:, None] * D) if weighted else D.crossprod(), rhs=D.T @ az, own=z.T @ az)
    WY = w * Y if width == 1 else w[:, None] * Y
    for k, ref in dict(gram=X.T @ (w[:, None] * X), rhs=X.T @ WY, own=Y.T @ WY).items():
        np.testing.assert_allclose(out[k], ref, atol=1e-10)
        assert np.shape(out[k]) == np.shape(ref)


def test_oversized_response_workspace_falls_back(data):
    D = design_matrix("~ f + x", data.iloc[:16])
    X = np.asarray(D)
    Y = np.ones((D.n, 20_000), order="F")
    assert _plan._normal_equations(D, Y, None, False) is None
    with XtX.design_fuse() as out:
        out.output(gram=D.crossprod(), rhs=D.T @ Y)
    np.testing.assert_allclose(out["gram"], X.T @ X, atol=1e-12)
    np.testing.assert_allclose(out["rhs"], X.T @ Y, atol=1e-12)


def test_wide_normal_equations(data):
    D = design_matrix("~ f + x", data)
    X = np.asarray(D)
    Y = np.asfortranarray(np.random.default_rng(7).normal(size=(D.n, 64)))
    with patch.object(_plan, "_normal_equations", wraps=_plan._normal_equations) as normal:
        with XtX.design_fuse() as out:
            out.output(gram=D.crossprod(), rhs=D.T @ Y)
        normal.assert_called_once()
        assert np.shares_memory(normal.call_args.args[1], Y)
    np.testing.assert_allclose(out["gram"], X.T @ X, atol=1e-12)
    np.testing.assert_allclose(out["rhs"], X.T @ Y, atol=1e-12)
    assert out["rhs"].flags.f_contiguous
    assert not np.shares_memory(out["gram"], out["rhs"])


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


def _loss_graph(D, b, kind, y, w, off, by):
    with XtX.design_fuse() as out:
        eta = D @ b + off
        value, d1, d2 = _scalar_loss(kind, y, w, eta)
        out.output(value=value.sum(), gradient=D.T @ d1, hessian=D.T @ (d2[:, None] * D),
                   curvature=d2, diag_hessian=XtX.gram_diagonal(D, weights=d2), eta=eta,
                   scores=XtX.design_statistic(D, "sum", by=by, weights=d1))
    return out


@pytest.mark.parametrize("kind", ["gaussian", "logit", "poisson", "huber"])
def test_loss_matches_dense(data, kind):
    rng = np.random.default_rng(2)
    y = {"logit": (data.y > 0).astype(float), "poisson": np.round(np.abs(data.y))}.get(kind, data.y).to_numpy()
    w, off = data["z"].to_numpy(), data["off"].to_numpy()
    for name, D in _forms(data):
        X = np.asarray(D)
        b = rng.normal(size=X.shape[1]) / 10
        value, d1, d2 = _scalar_loss(kind, y, w, X @ b + off)
        by = data["by"]
        labels = sorted(set(by))
        ref = {"value": value.sum(), "gradient": X.T @ d1, "hessian": X.T @ (d2[:, None] * X), "curvature": d2,
               "diag_hessian": np.diag(X.T @ (d2[:, None] * X)), "eta": X @ b + off,
               "scores": np.array([X[by == g].T @ d1[by == g] for g in labels])}
        out = _loss_graph(D, b, kind, y, w, off, by)
        assert list(out) == list(ref)
        for k, v in out.items():
            np.testing.assert_allclose(v, ref[k], rtol=1e-9, atol=1e-9, err_msg=f"{name}: {k}")
        assert list(out["scores"].index) == labels
        assert list(out["scores"].columns) == list(D.columns)


@pytest.mark.parametrize("kind", ["gaussian", "logit", "poisson", "huber"])
@pytest.mark.parametrize("nthreads", [1, 4])
def test_loss_matches_separate_products(kind, nthreads):
    """One combined request matches separate products across layouts: few
    numeric columns, more of them, one factor, several, slopes, interactions, products of variables, scaled rows and
    column subsets."""
    rng = np.random.default_rng(11)
    n = 5003
    d = pd.DataFrame(rng.normal(size=(n, 24)) / 4, columns=[f"x{j}" for j in range(24)])
    d["f"], d["g"], d["h"] = (pd.Categorical(rng.integers(0, k, n)) for k in (3, 12, 60))
    many = "+".join(f"x{j}" for j in range(24))
    y = rng.integers(0, 2, n).astype(float)
    w, off, s = rng.uniform(size=n), rng.normal(size=n) / 4, rng.uniform(.5, 2, n)
    w[rng.integers(0, n, 50)] = 0
    designs = {f: design_matrix(f, d) for f in (
        "~ x0", "~ x0 + x1 + x2", f"~ {many}", "~ f", "~ x0 + g", "~ x0 * g", "~ 0 + g", "~ x0 + f + g + h",
        f"~ {many} + f + g", "~ (x0 + x1) * g", "~ x0 * (f + g)", "~ x0:f + x1:g", "~ x1 + f * g",
        "~ x0 + C(f, contr.sum)", "~ C(f, contr.poly) * x0 + g", "~ x0 * x1 * f", "~ x0 * x1 + x2", f"~ {many} + f * g",
        "~ x0 + f:g + x0:x1:g", "~ poly(x0, 3) + g")}
    D = designs["~ x0 + f + g + h"]
    designs |= {"scaled": D * s, "columns": D[:, [0, 2, 5, 20]], "difference": D * s - D,
                "dense": XtX.from_array(np.asarray(D)), "dense, by row": XtX.from_array(np.asarray(D).copy("C")),
                "dense, few columns": XtX.from_array(np.asarray(designs["~ x0 + x1 + x2"]))}
    old, old_chunk = XtX.options()["threads"], XtX._core.min_chunk_rows(64)
    try:
        XtX.options(threads=nthreads)
        for name, D in designs.items():
            b = rng.normal(size=D.shape[1]) / 10
            for weights, offset in ((np.ones(n), 0), (w, off)):
                value, d1, d2 = _scalar_loss(kind, y, weights, D @ b + offset)
                ref = dict(value=value.sum(), gradient=D.T @ d1, hessian=D.T @ (d2[:, None] * D))
                for hessian in (True, False):
                    with XtX.design_fuse() as out:
                        loss, g, h = _scalar_loss(kind, y, weights, D @ b + offset)
                        out.output(value=loss.sum(), gradient=D.T @ g)
                        if hessian:
                            out.output(hessian=D.T @ (h[:, None] * D))
                    for k, v in out.items():
                        np.testing.assert_allclose(v, ref[k], rtol=1e-11, atol=1e-11 * np.abs(ref[k]).max(),
                                                   err_msg=f"{name}: {k}")
    finally:
        XtX._core.min_chunk_rows(old_chunk)
        XtX.options(threads=old)


def test_loss_outside_the_bounds_of_the_structured_kernels():
    """Values too large to regroup products take the fallback route."""
    rng = np.random.default_rng(12)
    d = pd.DataFrame({"x": rng.normal(size=300), "z": rng.normal(size=300) * 1e60, "f": rng.choice(list("abc"), 300)})
    y, b = rng.normal(size=300), np.array([.1, .2, .3e-60, .4, .5])
    D = design_matrix("~ x + z + f", d)
    X = np.asarray(D)
    with XtX.design_fuse() as out:
        residual = D @ b - y
        out.output(value=(residual**2).sum() / 2, gradient=D.T @ residual, hessian=D.crossprod())
    np.testing.assert_allclose(out["gradient"], X.T @ (X @ b - y), rtol=1e-9)
    np.testing.assert_allclose(out["hessian"], X.T @ X, rtol=1e-9)


def test_loss_and_products_together(data):
    D = design_matrix("~ x + f", data)
    X, y = np.asarray(D), data["y"].to_numpy()
    b, V = np.arange(5.0) / 10, np.eye(5)
    with XtX.design_fuse() as out:
        out.output(gradient=D.T @ (D @ b - y), xty=D.T @ y, diag_xvxt=XtX.quadratic_diagonal(D, V),
                   xb=D @ b, xtx=D.crossprod())
    np.testing.assert_allclose(out["xb"], X @ b)
    np.testing.assert_allclose(out["gradient"], X.T @ (X @ b - y))
    np.testing.assert_allclose(out["xty"], X.T @ y)
    np.testing.assert_allclose(out["diag_xvxt"], (X**2).sum(1))
    np.testing.assert_allclose(out["xtx"], X.T @ X)


def test_function_with_the_variance_of_the_predictor(data):
    D = design_matrix("~ x + f", data)
    X, V = np.asarray(D), np.diag(np.arange(1.0, 6))
    q = np.diag(X @ V @ X.T)
    with XtX.design_fuse() as out:
        v = XtX.quadratic_diagonal(D, V)
        out.output(value=v.sum(), gradient=D.T @ v)
    np.testing.assert_allclose(out["value"], q.sum())
    np.testing.assert_allclose(out["gradient"], X.T @ q)


def test_rows_that_are_not_finite():
    d = pd.DataFrame({"x": [1.0, np.inf, 3.0], "z": [1.0, 2.0, 4.0]})
    D, V, b = design_matrix("~ x + z", d), np.eye(3), np.ones(3)
    with np.errstate(invalid="ignore"):
        with XtX.design_fuse() as out:
            out.output(xb=D @ b, diag_xvxt=XtX.quadratic_diagonal(D, V), diag_xtx=XtX.gram_diagonal(D))
    np.testing.assert_allclose(out["xb"], [3, np.inf, 8])
    np.testing.assert_allclose(out["diag_xvxt"][[0, 2]], [3, 26])
    assert not np.isfinite(out["diag_xvxt"][1])
    np.testing.assert_allclose(out["diag_xtx"], [3, np.inf, 21])
    E = D[np.zeros(0, dtype=int)]
    with XtX.design_fuse() as out:
        out.output(xb=E @ b, diag_xvxt=XtX.quadratic_diagonal(E, V), diag_xtx=XtX.gram_diagonal(E))
    assert out["xb"].shape == out["diag_xvxt"].shape == (0,)
    np.testing.assert_array_equal(out["diag_xtx"], np.zeros(3))


def test_remote_products(data):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("d", data)
    R, D = design_matrix("~ f * x + z", con, table="d"), design_matrix("~ f * x + z", data)
    rng = np.random.default_rng(4)
    b, V = rng.normal(size=D.p), np.eye(D.p)
    s = data["z"].to_numpy()
    for r, X in ((R, np.asarray(D)), (R * R.column("z"), np.asarray(D) * s[:, None])):
        for y in ("y", ["y", "y2"]):
            ref = _oracle(X, b, data[y].to_numpy(), data["w"].to_numpy(), V, data["off"].to_numpy())
            multiple = isinstance(y, list)
            response = XtX.column_stack([r.column(k) for k in y]) if multiple else r.column(y)
            out = _products(r, b, response, r.column("w"), V, r.column("off"), multiple)
            assert list(out) == list(ref)
            for k, v in out.items():
                v = v.to_numpy() if k in ("xb", "eta", "diag_xvxt") else v
                if k in ("xb", "eta", "diag_xvxt"):  # (the database does not keep the order of the rows)
                    v, ref[k] = np.sort(v.ravel()), np.sort(ref[k])
                np.testing.assert_allclose(v, ref[k], rtol=1e-9, atol=1e-9, err_msg=k)
                assert np.shape(v) == np.shape(ref[k])


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("with_rhs", [False, True])
def test_graph_reuses_gram_without_aliasing(data, weighted, with_rhs):
    from XtX import _diagonals, _ops

    D = design_matrix("~ f + x", data)
    X, Y = np.asarray(D), data[["y", "y2"]].to_numpy()
    w = data.w.to_numpy() if weighted else np.ones(len(data))
    expected = X.T @ (w[:, None] * X)
    with (patch.object(_ops, "gram", wraps=_ops.gram) as gram,
          patch.object(_diagonals, "_struct_gram_diag", wraps=_diagonals._struct_gram_diag) as diagonal):
        with XtX.design_fuse() as out:
            weight = out.input(w) if weighted else None
            out.output(diag=XtX.gram_diagonal(D, weights=weight),
                       a=D.T @ (weight[:, None] * D) if weighted else D.crossprod(),
                       b=D.T @ (weight * D) if weighted else D.T @ D,
                       c=D.T @ (weight[:, None] * D) if weighted else D.crossprod(),
                       diag2=XtX.gram_diagonal(D, weights=weight))
            if with_rhs:
                out.output(rhs=D.T @ (weight[:, None] * Y if weighted else Y))
        gram.assert_called_once()
        diagonal.assert_not_called()
    for key in ("a", "b", "c", "diag", "diag2"):
        np.testing.assert_allclose(out[key], expected.diagonal() if key.startswith("diag") else expected, atol=1e-12)
        out[key][:] = np.nan
    if with_rhs:
        np.testing.assert_allclose(out["rhs"], X.T @ (w[:, None] * Y), atol=1e-12)


def test_graph_reuses_only_fresh_tiled_gram(data):
    from XtX import _diagonals, _ops

    D = design_matrix("~ f + x", data)
    X, w, y = np.asarray(D), data.w.to_numpy(), data.y.to_numpy()
    expected = X.T @ (w[:, None] * X)
    with XtX.design_fuse() as out:
        col = w[:, None]
        earlier = out.compute(D.T @ (col * D))
        earlier[:] = np.nan
        with (patch.object(_ops, "gram", wraps=_ops.gram) as gram,
              patch.object(_diagonals, "_struct_gram_diag", wraps=_diagonals._struct_gram_diag) as diagonal):
            out.output(a=D.T @ (col * D), b=D.T @ (col * D),
                       rhs=D.T @ (w * y), diag=XtX.gram_diagonal(D, weights=col))
            report = out.explain(out.outputs, analyze=True)
            assert "tiled row expressions" in report["optimizations"]
            gram.assert_not_called()
            diagonal.assert_not_called()
        later = out.compute(D.T @ (col * D))
        np.testing.assert_allclose(later, expected, atol=1e-12)
    np.testing.assert_allclose(out["a"], expected, atol=1e-12)
    out["a"][:] = np.nan
    np.testing.assert_allclose(out["b"], expected, atol=1e-12)
    np.testing.assert_allclose(out["diag"], expected.diagonal(), atol=1e-12)


def test_diagonal_reuse_observes_weights_and_range(data):
    from XtX import _diagonals

    D = design_matrix("~ x", data)
    w, other = data.w.to_numpy(), data.y.to_numpy()
    for weights in (other, w * 1e130):
        expected = XtX.gram_diagonal(D, weights=weights)
        with patch.object(_diagonals, "_struct_gram_diag", wraps=_diagonals._struct_gram_diag) as diagonal:
            with XtX.design_fuse() as out:
                out.output(a=D.T @ ((w if weights is other else weights)[:, None] * D),
                           diag=XtX.gram_diagonal(D, weights=weights))
            if weights is other:
                diagonal.assert_called_once()
        np.testing.assert_allclose(out["diag"], expected)


def test_graph_keeps_different_operations_apart(data):
    D = design_matrix("~ f + x", data)
    X, y, w = np.asarray(D), data.y.to_numpy(), data.w.to_numpy()
    b = np.arange(D.p) / 10
    with XtX.design_fuse() as out:  # the sum of a scaled design is not a part of the pass for its products
        S = np.exp(out.input(w)) * D
        out.output(a=D.T @ S, b=D.T @ y, c=S.sum())
    v = np.exp(w)[:, None]
    np.testing.assert_allclose(out["a"], X.T @ (v * X), rtol=1e-10)
    np.testing.assert_allclose(out["b"], X.T @ y, atol=1e-10)
    np.testing.assert_allclose(out["c"], (v * X).sum(axis=0), rtol=1e-10)
    with XtX.design_fuse() as out:
        e = D @ b[:, None]
        s = e.sum() * 0.
        with np.errstate(divide="ignore"):
            out.output(one=XtX.design_sweep(e, 1.), two=XtX.design_sweep(e, 2.), times=XtX.design_sweep(e, 2., "*"),
                       up=1. / out.compute(s * 0.), down=1. / out.compute(s * -0.))
    e = X @ b[:, None]
    for name, value in dict(one=e - 1, two=e - 2, times=e * 2, up=np.inf, down=-np.inf).items():
        np.testing.assert_allclose(out[name], value, atol=1e-12, err_msg=name)
    np.testing.assert_allclose(D.T @ (w[:, None] * D), X.T @ (w[:, None] * X), atol=1e-10)


def test_number_is_not_a_vector_of_weights(data):
    D = design_matrix("~ f + x", data)
    products = dict(scaled=lambda: D.T @ (D * 2),
                    diagonal=lambda: XtX.gram_diagonal(D, weights=2))
    for order in (("scaled", "diagonal"), ("diagonal", "scaled")):
        with pytest.raises(ValueError, match="one value per row"):
            with XtX.design_fuse() as out:
                out.output(**{name: products[name]() for name in order})


def test_integer_products_overflow_as_in_numpy(data):
    D = design_matrix("~ f + x", data)
    w, y = np.full(D.n, 100, dtype=np.int8), np.full(D.n, 2, dtype=np.int8)
    Y = np.column_stack([y, y + np.int8(1)])
    for u in (y, Y):
        with XtX.design_fuse() as out:
            a, z = out.input(w), out.input(u)
            az = a * z if u.ndim == 1 else a[:, None] * z
            out.output(gram=D.T @ (a[:, None] * D), rhs=D.T @ az, own=z.T @ az)
        wu = w * u if u.ndim == 1 else w[:, None] * u
        np.testing.assert_allclose(out["rhs"], D.T @ wu, atol=1e-10)
        np.testing.assert_array_equal(out["own"], u.T @ wu)
        assert np.asarray(out["own"]).dtype == (u.T @ wu).dtype
        with XtX.design_fuse() as out:
            z = out.input(u)
            out.output(gram=D.crossprod(), rhs=D.T @ z, own=z.T @ z)
        np.testing.assert_array_equal(out["own"], u.T @ u)
        assert np.asarray(out["own"]).dtype == (u.T @ u).dtype


def test_input_and_values_are_two_operations(data):
    D = design_matrix("~ f + x", data)
    with XtX.design_fuse() as out:
        s = XtX.design_statistic(D, "mean", by=data["g"])
        out.output(same=out.input(s), values=s.values)
    assert type(out["same"]) is not type(out["values"])


def test_edited_copy_is_another_design(data):
    D = design_matrix("~ f + x", data)
    X = np.asarray(D)
    E = XtX.from_array(X)
    E2 = copy.copy(E)
    E2._dense = 2 * X
    with XtX.design_fuse() as out:
        out.output(first=E.crossprod(), second=E2.crossprod())
    np.testing.assert_allclose(out["first"], X.T @ X, atol=1e-10)
    np.testing.assert_allclose(out["second"], 4 * (X.T @ X), atol=1e-10)


def test_factors_of_an_integer_product_are_planned_once(data):
    # (this went on forever: each plan dropped what the next one needed)
    D = design_matrix("~ f + x", data)
    b, k = np.full(D.p, .1), np.full(D.n, 3, dtype=np.int8)

    def results(w):
        v = w + (D @ b > 0)
        return D.T @ ((w + (D @ b > 1))[:, None] * D), D.crossprod(), D.T @ (v * w), D.T @ v, D.T @ (w[:, None] * D)

    with XtX.design_fuse() as out:
        out.output(**{str(i): r for i, r in enumerate(results(out.input(k)))})
    for i, r in enumerate(results(k)):
        np.testing.assert_allclose(out[str(i)], r, atol=1e-10)
