"""design_matrices(): the design, response, weights and offset of the same rows, against formulaic."""

import numpy as np
import pandas as pd
import pytest
from _frames import to_polars
from formulaic import model_matrix

import XtX


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"y": rng.normal(size=60), "x": rng.normal(size=60), "f": rng.choice(list("abc"), 60),
                      "w": rng.uniform(size=60), "o": rng.uniform(size=60), "k": rng.binomial(5, 0.5, 60)})
    d.loc[[3, 7], "x"] = np.nan
    d.loc[10, "y"] = np.nan
    d.loc[12, "f"] = None
    d.loc[14, "w"] = np.nan
    d.loc[16, "o"] = np.nan
    d.loc[18:20, "f"] = "only with a missing weight"
    d.loc[18:20, "w"] = np.nan
    return d


def oracle(formula, d, columns):
    """formulaic on the rows complete in every piece."""
    d = d.dropna(subset=columns)
    m = model_matrix(formula, d)
    return m.lhs.to_numpy(dtype=float), m.rhs.to_numpy(dtype=float), d.loc[m.rhs.index]


def test_same_rows(data):
    m = XtX.design_matrices("y ~ x * f", data, weights="w", offset="o", subset="k > 1")
    y, X, d = oracle("y ~ x * f", data[data.k > 1], ["w", "o", "x", "f", "y"])
    np.testing.assert_array_equal(np.asarray(m.x), X)
    np.testing.assert_array_equal(m.y, y[:, 0])
    np.testing.assert_array_equal(m.weights, d.w)
    np.testing.assert_array_equal(m.offset, d.o)
    np.testing.assert_array_equal(m.na_action, np.setdiff1d(np.flatnonzero(data.k > 1), d.index))
    np.testing.assert_array_equal(m.x.column("w"), d.w)
    assert list(m.x.index) == list(d.index)
    assert m.x.structured and m.model_spec is m.x.model_spec and m.ylevels is None
    assert not any("only" in c for c in m.x.columns)


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_arrays_expressions_and_frames(data, backend):
    if backend == "polars":
        pytest.importorskip("polars")
    a = XtX.design_matrices("np.exp(y) ~ x + f", data, weights="2 * w", offset="o", subset="k > 1")
    frame = data if backend == "pandas" else to_polars(data)
    for b in (XtX.design_matrices("np.exp(y) ~ x + f", frame, weights=2 * data.w, offset=data.o.to_numpy(),
                                  subset=data.k > 1),
              XtX.design_matrices("np.exp(y) ~ x + f", frame, weights="2 * w", offset="o", subset="k > 1")):
        for k in ("x", "y", "weights", "offset", "na_action"):
            np.testing.assert_array_equal(np.asarray(getattr(a, k)), np.asarray(getattr(b, k)))


def test_nothing_to_drop_and_no_response(data):
    d = data.dropna()
    m = XtX.design_matrices("~ x", d, context={})
    assert m.y is m.weights is m.offset is m.na_action is None and m.x.n == len(d)
    assert repr(m) == f"<XtX design matrices: x on {len(d)} rows>"
    m = XtX.design_matrices("~ x + h", pd.DataFrame({"x": np.arange(3.0), "h": list("aba")}), weights=[1, np.nan, 2])
    np.testing.assert_array_equal(np.asarray(m.x), [[1, 0], [1, 2]])


def test_responses(data):
    d = data.assign(c=pd.Categorical(data.f.where(data.w.notna()), categories=["z", "c", "b", "a"]), b=data.k > 2)
    m = XtX.design_matrices("f ~ x", d, weights="w")
    keep = d[["f", "x", "w"]].notna().all(axis=1)
    assert m.ylevels == ["a", "b", "c"]
    assert list(m.y) == list(d.f[keep])
    m = XtX.design_matrices("c ~ x", d, weights="w")
    assert m.ylevels == ["c", "b", "a"] and list(m.y) == list(d.f[keep])
    m = XtX.design_matrices("k + I(5 - k) ~ x", d)
    np.testing.assert_array_equal(m.y, np.column_stack([d.k, 5 - d.k])[d.x.notna()])
    m = XtX.design_matrices("b ~ x", d)
    np.testing.assert_array_equal(np.asarray(m.y, dtype=float), d.b[d.x.notna()])


def test_missing_values(data):
    m = XtX.design_matrices("y ~ x", data, weights="w", na_action="ignore")
    assert m.x.n == 60 and np.isnan(m.y[10]) and np.isnan(m.weights[14]) and m.na_action is None
    m = XtX.design_matrices("f ~ 1", data, na_action="ignore")
    assert pd.isna(m.y[12])
    for formula, kw in (("y ~ 1", {}), ("k ~ x", {}), ("k ~ 1", {"weights": "w"}), ("k ~ 1", {"offset": "o"})):
        with pytest.raises(ValueError):
            XtX.design_matrices(formula, data, na_action="raise", **kw)
        ok = XtX.design_matrices(formula, data, na_action="raise", subset=data.notna().all(axis=1), **kw)
        assert ok.x.n == data.notna().all(axis=1).sum()
    # a term that formulaic builds densely
    m = XtX.design_matrices("y ~ x:2", data, weights="w")
    assert not m.x.structured
    keep = data[["y", "x", "w"]].notna().all(axis=1)
    np.testing.assert_array_equal(np.asarray(m.x)[:, -1], 2 * data.x[keep])
    np.testing.assert_array_equal(m.y, data.y[keep])


@pytest.mark.parametrize("source", ["table", "parquet"])
def test_remote(data, source, tmp_path):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("frame", data)
    con.execute("CREATE TABLE d AS SELECT * FROM frame")
    src, kw = con, {"table": "d"}
    if source == "parquet":
        con.execute(f"COPY d TO '{tmp_path / 'd.parquet'}' (FORMAT PARQUET)")
        src, kw = str(tmp_path / "d.parquet"), {}
    names = ["xtwx", "xtwy", "ytwy"]
    args = {"weights": "w", "offset": "o", "subset": "k > 1"}
    mem = XtX.design_matrices("y ~ x * f", data, **args)
    rem = XtX.design_matrices("y ~ x * f", src, **args, **kw)
    assert rem.x.shape == mem.x.shape and rem.x.columns == mem.x.columns
    for k in ("y", "weights", "offset"):
        np.testing.assert_allclose(np.sort(np.asarray(getattr(rem, k))), np.sort(getattr(mem, k)))
    a = XtX.design_products(mem.x, y=mem.y, w=mem.weights, outputs=names)
    b = XtX.design_products(rem.x, y=rem.y, w=rem.weights, outputs=names)
    for k in names:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-10, atol=1e-10)
    z = XtX.design_reduce(rem.x, lambda X, y, w: X.T @ (w * y), rem.y, rem.weights)
    np.testing.assert_allclose(z, mem.x.T @ (mem.weights * mem.y))
    two = XtX.design_matrices("k + I(5 - k) ~ x", src, **kw)
    assert two.y.shape == (58, 2)
    np.testing.assert_allclose(np.asarray(two.y).sum(axis=1), 5)
    m = XtX.design_matrices("~ x", src, **kw)
    assert m.y is None and m.x.n == 58
    with pytest.raises(NotImplementedError, match="must be numeric"):
        XtX.design_matrices("f ~ x", src, **kw)
    with pytest.raises(TypeError, match="string"):
        XtX.design_matrices("y ~ x", src, weights=data.w, **kw)


def test_errors(data):
    D = XtX.design_matrix("~ x", data)
    for call, error, message in (
            (lambda: XtX.design_matrices(D, data), TypeError, "design_matrix"),
            (lambda: XtX.design_matrices(D.model_spec, data), TypeError, "design_matrix"),
            (lambda: XtX.design_matrices("y ~ x", data, table="d"), ValueError, "remote"),
            (lambda: XtX.design_matrices("y ~ x", data, weights=np.ones(3)), ValueError, "`weights`"),
            (lambda: XtX.design_matrices("y ~ x", data, weights="f"), TypeError, "not numeric"),
            (lambda: XtX.design_matrices("y ~ x", data, offset="nothing"), ValueError, "nothing"),
            (lambda: XtX.design_matrices("y ~ x", data, subset=np.arange(60)), ValueError, "booleans")):
        with pytest.raises(error, match=message):
            call()
