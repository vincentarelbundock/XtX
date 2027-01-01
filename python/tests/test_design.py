import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix
from formulaic.errors import FactorEncodingError

import XtX
from XtX import quadratic_diagonal
from _frames import design_matrix, moments, to_polars
from _roundoff import assert_within_roundoff

FORMULAS = [
    "y ~ x + z",
    "y ~ g + x",
    "y ~ g * h + x",
    "y ~ g:x + h * z",
    "y ~ 0 + g + h",
    "y ~ g:h",
    "y ~ 0 + g:h",
    "y ~ x:z:u",
    "y ~ g:x:z",
    "y ~ x:g:z + h",
    "y ~ C(g, contr.sum) * x",
    "y ~ C(h, contr.helmert):z + g",
    "y ~ C(g, contr.poly):x:u",
    "y ~ poly(x, 3) + g",
    "y ~ poly(x, 2):g",
    "y ~ np.log(z) * h",
    "y ~ center(x) + scale(z):g",
    "y ~ b * x",
    "y ~ C(k) + x",
    "y ~ bs(z, df=4):h",
    "y ~ g * h * x",
    "y ~ (g + h + x)**2",
    "y ~ x + I(x**2):g",
    "y ~ 1",
    "y ~ 0 + x",
]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 6000
    return pd.DataFrame(
        dict(
            y=rng.normal(size=n),
            x=rng.normal(size=n) * 3,
            z=rng.uniform(size=n),
            u=rng.normal(size=n),
            g=pd.Categorical(rng.choice(list("abcde"), n)),
            h=rng.choice(list("XYZ"), n),
            k=rng.choice([1, 2, 3, 4], n),
            b=rng.choice([True, False], n),
            w=rng.uniform(size=n),
        )
    )


def same_bits(a, b):
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(a.view(np.int64), b.view(np.int64))


def close(a, b, tol=1e-12):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.max(np.abs(a - b), initial=0) <= tol * max(1.0, np.max(np.abs(b), initial=0))


@pytest.mark.parametrize("formula", FORMULAS)
def test_matrix_identical_to_formulaic(data, formula):
    D = design_matrix(formula, data)
    mm = model_matrix(formula, data).rhs
    assert D.columns == list(mm.columns)
    assert same_bits(np.asarray(D), mm.to_numpy(dtype=np.float64))
    assert D._structure is not None


@pytest.mark.parametrize("formula", FORMULAS)
def test_products_match_dense(data, formula):
    D = design_matrix(formula, data)
    X = np.asarray(D)
    p = D.p
    rng = np.random.default_rng(2)
    B = rng.normal(size=(p, 3))
    V = rng.normal(size=(p, p))
    V = V @ V.T
    w = data.w.to_numpy()
    y = data.y.to_numpy()
    assert D.structured
    assert close(D.crossprod(), X.T @ X)
    assert close(D.crossprod(weights=w), X.T @ (X * w[:, None]))
    assert close(D.T @ y, X.T @ y)
    assert close(D.T @ np.c_[y, w], X.T @ np.c_[y, w])
    assert close(D @ B, X @ B)
    assert close(D @ B[:, 0], X @ B[:, 0])
    assert close(D.sum(), X.sum(axis=0))
    assert close(D.sum(weights=w), w @ X)
    assert close(D.mean(), X.mean(axis=0))
    assert close(D.sum(axis=1), X.sum(axis=1))
    assert close(y @ D, y @ X)
    assert close(quadratic_diagonal(D, V), np.sum((X @ V) * X, axis=1))
    groups = pd.DataFrame(X).groupby(data.h.to_numpy()).sum()
    assert close(XtX.design_statistic(D, by=data.h).to_numpy(), groups.to_numpy())
    m = moments(D, y, weights=w)
    assert close(m["xtx"], X.T @ (X * w[:, None]))
    assert close(m["xty"], X.T @ (w * y))
    assert close(m["yty"], np.sum(w * y * y))


@pytest.mark.parametrize("threads", [1, 4])
def test_indicator_fill(threads):
    """The indicators of a factor: zeros, then one entry per row. Levels in any order, some without rows."""
    n = 20_000  # several blocks of 2048 rows for each of 4 threads
    rng = np.random.default_rng(3)
    f = rng.integers(0, 40, n)
    f[f == 7] = 8
    g = rng.integers(0, 3, n)
    data = pd.DataFrame({"f": pd.Categorical(f, categories=range(40)), "g": pd.Categorical(g, categories=[2, 0, 1])})
    F = (f[:, None] == np.arange(40)).astype(float)
    G = (g[:, None] == np.array([2, 0, 1])).astype(float)
    old = XtX.options()["threads"]
    try:
        XtX.options(threads=threads)
        assert same_bits(np.asarray(design_matrix("~ f + g", data)), np.column_stack([np.ones(n), F[:, 1:], G[:, 1:]]))
        assert same_bits(np.asarray(design_matrix("~ 0 + f + g", data)), np.column_stack([F, G[:, 1:]]))
    finally:
        XtX.options(threads=old)


def test_products_across_thread_counts(data):
    D = design_matrix("y ~ g * h * x + poly(z, 2)", data)
    y, b, V = data.y.to_numpy(), np.linspace(-1, 1, D.p), np.eye(D.p)
    X = model_matrix("y ~ g * h * x + poly(z, 2)", data).rhs.to_numpy(dtype=np.longdouble)
    expected = X @ b, (X * X).sum(axis=1), X.T @ X, X.T @ y
    scale = abs(X) @ abs(b), expected[1], abs(X).T @ abs(X), abs(X).T @ abs(y)

    def products():
        return D @ b, quadratic_diagonal(D, V), D.crossprod(), D.T @ y

    old = XtX.options()["threads"]
    old_chunk = XtX._core.min_chunk_rows(64)
    try:
        for threads in (1, 4):
            XtX.options(threads=threads)
            counts = D.p, D.p, D.n, D.n
            for got, repeat, ref, size, terms in zip(products(), products(), expected, scale, counts):
                assert same_bits(got, repeat)
                assert_within_roundoff(got, ref, size, terms)
    finally:
        XtX.options(threads=old)
        XtX._core.min_chunk_rows(old_chunk)


def test_new_data_uses_training_state(data):
    f = "y ~ poly(x, 2) * g + center(z):h"
    D = design_matrix(f, data)
    mm = model_matrix(f, data).rhs
    new = data.iloc[:80]
    new = new[new.g != "a"]
    D2 = design_matrix(D, new)
    assert same_bits(np.asarray(D2), mm.model_spec.get_model_matrix(new).to_numpy(dtype=np.float64))
    assert D2.columns == D.columns
    assert not hasattr(D, "with_data")  # (design_matrix(D, data) is the one way)


def test_new_levels_are_errors(data):
    """As in R: formulaic warns, and encodes the row as zeros, which is the reference level."""
    D = design_matrix("y ~ g * x + C(h, contr.sum):z", data)
    new = data.iloc[:30].astype({"h": object, "g": object})
    for column, expr in (("g", "g"), ("h", "C(h, contr.sum)")):
        d = new.copy()
        d.loc[d.index[2], column] = "zzz"
        with pytest.raises(FactorEncodingError, match=re.escape(f"factor `{expr}` has new level 'zzz'")):
            design_matrix(D, d)
    assert same_bits(np.asarray(design_matrix(D, new)), np.asarray(D)[:30])


def test_missing_values_dropped_like_formulaic(data):
    d = data.copy()
    d.loc[5, "x"] = np.nan
    d["h"] = d["h"].astype(object)
    d.loc[9, "h"] = None
    D = design_matrix("y ~ h * x", d)
    mm = model_matrix("y ~ h * x", d).rhs
    assert D.shape == mm.shape
    assert list(D.index) == list(mm.index)
    assert same_bits(np.asarray(D), mm.to_numpy(dtype=np.float64))


def test_non_finite_products_match_dense_values(data):
    d = data.copy()
    d.loc[3, "x"] = np.inf
    d.loc[4, "z"] = np.nan
    D = design_matrix("y ~ g * x + z", d, na_action="ignore")
    X = np.asarray(D)
    assert not D.structured
    assert not XtX.design_finite(D)
    with np.errstate(all="ignore"):
        G = X.T @ X
        assert np.array_equal(D.crossprod(), G, equal_nan=True)
        b = np.ones(D.p)
        # the row kernel sums in column order, BLAS in blocks: same
        # non-finite pattern, values equal up to rounding
        assert np.allclose(D @ b, X @ b, equal_nan=True, rtol=1e-12)


def test_design_finite(data):
    assert XtX.design_finite(design_matrix("y ~ g * x", data))
    d = data.copy()
    d.loc[0, "x"] = 1e200
    D = design_matrix("y ~ x:z:u", d)
    assert XtX.design_finite(D) == bool(np.all(np.isfinite(np.asarray(D))))


def test_statistics(data):
    D = design_matrix("y ~ g + x", data)
    X = np.asarray(D)
    w = data.w.to_numpy()
    s = XtX.design_statistic(D)
    assert isinstance(s, np.ndarray) and close(s, X.sum(axis=0))
    m = XtX.design_statistic(D, "mean", weights=w)
    assert close(m, (w @ X) / w.sum())
    by = XtX.design_statistic(D, "mean", by=data.g, weights=w)
    sw = pd.Series(w).groupby(data.g.to_numpy(), observed=True).sum().to_numpy()
    exp = pd.DataFrame(X * w[:, None]).groupby(data.g.to_numpy(), observed=True).sum().to_numpy() / sw[:, None]
    assert close(by.to_numpy(), exp)
    assert list(by.index) == ["a", "b", "c", "d", "e"]
    with pytest.raises(ValueError):
        XtX.design_statistic(D, "median")


def test_dense_input():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(500, 4))
    D = XtX.from_array(X)
    assert not D.structured
    assert close(D.crossprod(), X.T @ X)
    assert close(D @ np.ones(4), X.sum(axis=1))
    assert close(quadratic_diagonal(D, np.eye(4)), np.sum(X * X, axis=1))
    assert close(quadratic_diagonal(X, np.eye(4)), np.sum(X * X, axis=1))


def test_polars(data):
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    d = pl.from_pandas(data.assign(g=data.g.astype(str)))
    f = "y ~ g * x + h"
    D = design_matrix(f, d)
    mm = model_matrix(f, d).rhs
    assert D.columns == list(mm.columns)
    assert same_bits(np.asarray(D), np.asarray(mm.to_numpy(), dtype=np.float64))
    assert D.structured


def numeric_products(D):
    """The columns of a design that are products involving a numeric factor:
    XtX computes them in float64, and to_formulaic() gives them as float64."""
    if D._structure is None:
        return set()
    return {nm for t in D._structure.terms
            if len(t.components) > 1 and any(c.kind == "n" for c in t.components) for nm in t.names}


def same_model_matrix(a, b, float64=()):
    """Two formulaic ModelMatrix objects: same type, dtypes, names, index,
    values (bit for bit) and model spec output; the columns in `float64`
    (numeric_products()) are float64 in `a` whatever their dtype in `b`."""
    wa, wb = a.__wrapped__, b.__wrapped__
    assert type(wa) is type(wb)
    assert a.model_spec.output == b.model_spec.output
    assert list(a.model_spec.column_names) == list(b.model_spec.column_names)
    float64 = set(float64)
    if hasattr(wa, "schema"):  # polars
        import polars as pl

        assert wa.columns == wb.columns
        assert dict(wa.schema) == {nm: pl.Float64 if nm in float64 else dt for nm, dt in wb.schema.items()}
        assert same_bits(wa.to_numpy().astype(np.float64), wb.to_numpy().astype(np.float64))
    elif isinstance(wa, pd.DataFrame):
        assert list(wa.columns) == list(wb.columns)
        assert list(wa.dtypes) == [np.dtype(np.float64) if nm in float64 else dt for nm, dt in wb.dtypes.items()]
        assert wa.index.equals(wb.index)
        assert same_bits(wa.to_numpy(dtype=np.float64), wb.to_numpy(dtype=np.float64))
    else:
        assert wa.dtype == (np.result_type(wb.dtype, np.float64) if float64 else wb.dtype)
        if hasattr(wa, "toarray"):
            wa, wb = wa.toarray(), wb.toarray()
        assert same_bits(wa, wb)
    return True


# integer and boolean variables: formulaic keeps integer dtypes
INT_FORMULAS = ["y ~ k", "y ~ 0 + k", "y ~ 0 + k:b", "y ~ k * g", "y ~ 0 + k:g", "y ~ 0 + b", "y ~ I(k * 2) + center(k)"]


@pytest.mark.parametrize("output", ["pandas", "numpy", "sparse"])
@pytest.mark.parametrize("formula", FORMULAS + INT_FORMULAS)
def test_to_formulaic(data, formula, output):
    D = design_matrix(formula, data)
    assert same_model_matrix(D.to_formulaic(output), model_matrix(formula, data, output=output).rhs,
                             numeric_products(D))


@pytest.mark.parametrize("output", ["narwhals", "pandas", "numpy", "sparse"])
@pytest.mark.parametrize("formula", FORMULAS + INT_FORMULAS)
def test_to_formulaic_polars(data, formula, output):
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")  # formulaic's model_matrix() encodes polars factors through pyarrow
    ps = to_polars(data.assign(g=data.g.astype(str)))
    D = design_matrix(formula, ps)
    assert same_model_matrix(D.to_formulaic(output), model_matrix(formula, ps, output=output).rhs,
                             numeric_products(D))


def test_polars_factors_as_pandas(data):
    # polars factors (string, categorical, enum) give the design of
    # the same pandas data, with or without pyarrow (polars' to_pandas() needs it)
    pl = pytest.importorskip("polars")
    d = data.iloc[:500].assign(h=data.h.iloc[:500].astype(object))
    d.loc[d.index[3], "h"] = None
    ps = to_polars(d).with_columns(e=pl.Series(d["h"].tolist(), dtype=pl.Enum(["Z", "X", "Y", "W"])))
    # a polars categorical has its categories in the order they occur (as has its to_pandas())
    de = d.assign(e=pd.Categorical(d["h"], categories=["Z", "X", "Y", "W"], ordered=True),
                  g=pd.Categorical(d["g"].astype(str), categories=ps["g"].unique(maintain_order=True).to_list()))
    # (not booleans: formulaic encodes a polars boolean as a factor, a pandas one as a number)
    for f in ["y ~ g * x + h", "y ~ g:h + k", "y ~ e + x", "y ~ 0 + e:g + k:x"]:
        D, E = design_matrix(f, ps), design_matrix(f, de)
        assert D.columns == E.columns
        assert np.array_equal(np.asarray(D), np.asarray(E))
        X = model_matrix(f, de).rhs.to_numpy(dtype=np.longdouble)
        gram = X.T @ X
        scale = abs(X).T @ abs(X)
        for design in (D, E):
            assert_within_roundoff(design.crossprod(), gram, scale, len(X))
    for key in ["g", "e"]:  # a categorical and an enum key (one missing value: refused, as in pandas)
        if key == "e":
            ps, de = ps.slice(4), de.iloc[4:]
        D, E = design_matrix("y ~ x", ps), design_matrix("y ~ x", de)
        G, H = XtX.design_groups(D, ps[key]), XtX.design_groups(E, de[key])
        assert np.array_equal(G.codes, H.codes)
        assert list(G.levels) == list(H.levels) == [key]
        assert G.levels[key].astype(str).tolist() == H.levels[key].astype(str).tolist()


# narrow numeric variables: XtX evaluates them as float64 before products
# (no integer wraparound, no float32 rounding), unlike formulaic
def narrow_data(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "a": rng.integers(-120, 120, n).astype(np.int8),
        "b": rng.integers(-120, 120, n).astype(np.int8),
        "u": rng.integers(0, 250, n).astype(np.uint8),
        "v": rng.integers(0, 250, n).astype(np.uint8),
        "s": rng.integers(-30000, 30000, n).astype(np.int16),
        "z": (rng.normal(size=n) * 100).astype(np.float32),
        "w": rng.normal(size=n).astype(np.float32),
        "x": rng.normal(size=n),
        "f": pd.Categorical(rng.choice(list("pqr"), n)),
    })


NARROW = {  # formula: the products of the float64 variables, column by column
    "0 + a:b": lambda d, c: [c("a") * c("b")],
    "0 + u:v": lambda d, c: [c("u") * c("v")],
    "0 + s:a": lambda d, c: [c("s") * c("a")],
    "0 + z:w": lambda d, c: [c("z") * c("w")],
    "0 + a:z + u:x": lambda d, c: [c("a") * c("z"), c("u") * c("x")],
    "0 + a:u:s": lambda d, c: [c("a") * c("u") * c("s")],
    "0 + z:w:s": lambda d, c: [c("z") * c("w") * c("s")],
    "0 + f:a": lambda d, c: [(d.f == lv).to_numpy() * c("a") for lv in "pqr"],
    "0 + f:u:z": lambda d, c: [(d.f == lv).to_numpy() * c("u") * c("z") for lv in "pqr"],
}


def narrow_reference(formula, d):
    return np.column_stack(NARROW[formula](d, lambda nm: d[nm].to_numpy(dtype=np.float64)))


@pytest.mark.parametrize("formula", list(NARROW))
def test_narrow_numeric_products_are_float64(formula):
    d = narrow_data(60, 3)
    # rows that overflow or round in the narrow types
    d.loc[0, ["a", "b", "u", "v", "s"]] = [100, 100, 200, 200, 300]
    d.loc[0, ["z", "w"]] = [100.0, 1.23]
    d.loc[0, "f"] = "p"
    D = design_matrix(formula, d)
    assert D.structured
    X = np.asarray(D)
    assert same_bits(X, narrow_reference(formula, d))
    mm = model_matrix(formula, d)
    narrow = [j for j, dt in enumerate(mm.dtypes) if dt != np.float64]
    # formulaic's narrow arithmetic differs (a dummy times one variable is exact)
    assert narrow and np.array_equal(mm.to_numpy(dtype=np.float64), X) == (formula == "0 + f:a")

    for output in ("pandas", "numpy", "sparse"):
        M = D.to_formulaic(output).__wrapped__
        if output == "pandas":
            vals, dts = M.to_numpy(dtype=np.float64), list(M.dtypes)
            assert list(M.columns) == D.columns
        else:
            vals = M.toarray() if output == "sparse" else M
            dts = [M.dtype] * D.p
            vals = np.asarray(vals, dtype=np.float64)
        # the sparse matrix leaves out the zeros (-0 included)
        assert (np.array_equal if output == "sparse" else same_bits)(vals, X), output
        # every column is a product involving a numeric variable: float64
        assert all(dt == np.float64 for dt in dts), output

    rng = np.random.default_rng(1)
    b = rng.normal(size=D.p)
    y = rng.normal(size=D.n)
    np.testing.assert_allclose(D @ b, X @ b, rtol=1e-12)
    np.testing.assert_allclose(D.T @ y, X.T @ y, rtol=1e-12)
    np.testing.assert_allclose(D.crossprod(), X.T @ X, rtol=1e-12)
    i = np.array([0, 5, 0, 17, 3])
    assert same_bits(np.asarray(D[i]), X[i])
    Fi = D[i].to_formulaic("pandas")
    assert same_bits(Fi.to_numpy(dtype=np.float64), X[i])
    assert list(Fi.dtypes) == list(D.to_formulaic("pandas").dtypes)
    new = narrow_data(25, 4)
    new.loc[1, ["a", "b", "u", "v", "s"]] = [-128, -128, 255, 255, -30000]
    E = design_matrix(D, new)
    assert same_bits(np.asarray(E), narrow_reference(formula, new))
    M = E.to_formulaic("numpy").__wrapped__
    assert M.dtype == np.float64 and same_bits(M, np.asarray(E))


def test_narrow_numeric_dtypes():
    d = pd.DataFrame({"a": np.array([100, 3], dtype=np.int8), "b": np.array([100, 4], dtype=np.int8),
                      "z": np.array([100.0, 1.23], dtype=np.float32), "w": np.array([1.23, 2.0], dtype=np.float32),
                      "f": pd.Categorical(["p", "q"])})
    D = design_matrix("0 + a:b", d)
    assert np.asarray(D)[:, 0].tolist() == [10000.0, 12.0]
    F = D.to_formulaic()
    assert F.dtypes.tolist() == [np.float64] and F["a:b"].tolist() == [10000.0, 12.0]
    # the dtypes do not depend on the data: float64 also where int8 is exact
    E = D[[1]]
    assert E.to_formulaic().dtypes.tolist() == [np.float64] and E.to_formulaic()["a:b"].tolist() == [12.0]
    f = "0 + a + z + f + z:w + f:a"
    D = design_matrix(f, d)
    F = D.to_formulaic()
    mm = model_matrix(f, d)
    # a variable's own column, and dummies, keep formulaic's dtype
    assert F.dtypes.tolist() == mm.dtypes.tolist()[:4] + [np.float64] * 2
    assert F["z:w"].iloc[0] == 100.0 * float(np.float32(1.23)) != 123.0
    assert same_bits(F.to_numpy(dtype=np.float64), np.asarray(D))
    for E in (D[[1]], D[[0, 0]], design_matrix(D, d.iloc[::-1])):
        assert E.to_formulaic().dtypes.tolist() == F.dtypes.tolist()


def test_narrow_numeric_products_polars():
    pl = pytest.importorskip("polars")
    d = narrow_data(30, 5)
    d.loc[0, ["a", "b", "z", "w"]] = [100, 100, 100.0, 1.23]
    ps = pl.from_pandas(d.drop(columns="f"))
    D = design_matrix("0 + a + a:b + z:w", ps)
    X = np.asarray(D)
    ref = d[["a", "b", "z", "w"]].to_numpy(dtype=np.float64)
    assert same_bits(X, np.column_stack([ref[:, 0], ref[:, 0] * ref[:, 1], ref[:, 2] * ref[:, 3]]))
    M = D.to_formulaic("narwhals").__wrapped__
    assert M.schema["a"] == pl.Int8 and M.schema["a:b"] == pl.Float64 and M.schema["z:w"] == pl.Float64
    assert np.array_equal(M.to_numpy().astype(np.float64), X)


SCALED = {  # formula: the products of the float64 variables (formulaic squares the scale of a term with a
    # categorical factor that spans the intercept, C(...):2; XtX keeps formulaic's matrix)
    "0 + a:2": lambda d, c: [2 * c("a")],
    "0 + u:3": lambda d, c: [3 * c("u")],
    "0 + t:2": lambda d, c: [2 * c("t")],
    "a:b:2": lambda d, c: [np.ones(len(d)), 2 * (c("a") * c("b"))],
    "0 + s:a:2 + x": lambda d, c: [c("x"), 2 * (c("s") * c("a"))],
    "0 + C(a, levels=[-120, 100]):u:2": lambda d, c: [4 * ((c("a") == lv) * c("u")) for lv in (-120, 100)],
}


@pytest.mark.parametrize("formula", list(SCALED))
def test_scaled_terms_are_float64(formula):
    # a term scaled by a constant is formulaic's matrix, built from float64 numeric variables (xtx#cjg1)
    d = narrow_data(40, 6)
    d["a"] = np.where(np.arange(40) % 2, -120, 100).astype(np.int8)
    d["t"] = np.arange(40) % 3 == 0
    d.loc[0, ["b", "u", "s"]] = [100, 200, 300]
    D = design_matrix(formula, d)
    X = np.asarray(D)
    ref = np.column_stack(SCALED[formula](d, lambda nm: d[nm].to_numpy(dtype=np.float64)))
    assert same_bits(X, ref)
    mm = model_matrix(formula, d)
    assert list(mm.columns) == D.columns
    # formulaic's narrow arithmetic overflows (not with booleans)
    assert np.array_equal(mm.to_numpy(dtype=np.float64), X) == (formula == "0 + t:2")
    assert all(dt == np.float64 for dt in D.to_formulaic("pandas").dtypes)
    new = narrow_data(10, 7)
    new["a"] = np.full(10, 100, dtype=np.int8)
    new["t"] = np.ones(10, dtype=bool)
    new.loc[1, ["b", "u", "s"]] = [-128, 255, -30000]
    assert same_bits(np.asarray(design_matrix(D, new)),
                     np.column_stack(SCALED[formula](new, lambda nm: new[nm].to_numpy(dtype=np.float64))))


def test_scaled_terms_keep_categoricals_and_transforms():
    d = pd.DataFrame({"a": np.array([100, 2, 3, 2], dtype=np.int8), "x": [1.0, 2.0, 3.0, 4.0]})
    # an integer variable as a categorical keeps its level names
    D = design_matrix("C(a) + x:2", d)
    assert D.columns == list(model_matrix("C(a) + x:2", d).columns) == ["Intercept", "C(a)[T.3]", "C(a)[T.100]", "x"]
    # a stateful transform keeps its state for new data
    D = design_matrix("center(a):2", d)
    assert np.asarray(design_matrix(D, d.iloc[:1]))[:, 1].tolist() == [2 * (100 - 26.75)]
    pl = pytest.importorskip("polars")
    D = design_matrix("0 + a:2", pl.from_pandas(d))
    assert np.asarray(D)[:, 0].tolist() == [200.0, 4.0, 6.0, 4.0]


def test_scaled_terms_widen_multi_column_factors():
    # a numeric factor with several narrow columns (a matrix or a dict of columns) is also float64
    d = pd.DataFrame({"a": np.array([100, -100, 3], dtype=np.int8), "u": np.array([200, 1, 2], dtype=np.uint8)})
    ctx = {"two": lambda x: np.column_stack([x, x // 2]), "cols": lambda x, y: {"p": x, "q": y}}
    a, u = d.a.to_numpy(np.float64), d.u.to_numpy(np.float64)
    for f, ref in [("0 + two(a):2", [2 * a, 2 * (d.a.to_numpy() // 2).astype(np.float64)]),
                   ("0 + cols(a, u):2", [2 * a, 2 * u]), ("0 + cols(a, u):u:3", [3 * (a * u), 3 * (u * u)])]:
        D = design_matrix(f, d, context=ctx)
        assert D.columns == list(model_matrix(f, d, context=ctx).columns)
        assert same_bits(np.asarray(D), np.column_stack(ref)), f
        assert all(dt == np.float64 for dt in D.to_formulaic("pandas").dtypes)


def same_sparse(S, X, fmt="csc"):
    """S is scipy.sparse's matrix of X, bit for bit (+0 and -0 left out, nan and inf kept)."""
    import scipy.sparse

    R = (scipy.sparse.csc_matrix if fmt == "csc" else scipy.sparse.csr_matrix)(np.asarray(X, dtype=np.float64))
    return (scipy.sparse.issparse(S) and S.format == fmt and S.dtype == np.float64 and S.shape == R.shape
            and np.array_equal(S.indptr, R.indptr) and np.array_equal(S.indices, R.indices)
            and same_bits(S.data, R.data))


@pytest.mark.parametrize("formula", FORMULAS[::2] + ["y ~ g * h * x", "y ~ g:x:z"])
def test_to_sparse(data, formula):
    D = design_matrix(formula, data)
    for fmt in ("csc", "csr"):
        assert same_sparse(D.to_sparse(fmt), np.asarray(D), fmt)
    assert same_sparse(D.to_sparse(), D.to_formulaic("sparse").toarray())
    rng = np.random.default_rng(7)
    s = rng.normal(size=D.n)
    s[::5] = 0.0
    s[1::7] = -1.0
    s[2::9] = 1e-320  # underflows to zero in some entries
    for E in (s * D, -D, (s * D)[rng.integers(0, D.n, 50)], 0 * D):
        assert same_sparse(E.to_sparse(), np.asarray(E))
        assert same_sparse(E.to_sparse("csr"), np.asarray(E), "csr")
    for E in (D[[]], D[np.zeros(D.n, dtype=bool)], (s * D)[:0]):
        S = E.to_sparse()
        assert S.shape == (0, D.p) and S.nnz == 0 and same_sparse(S, np.asarray(E))


def test_to_sparse_nonfinite_and_dense(data):
    d = data.head(40).copy()
    d.loc[[1, 5], "x"] = np.inf
    d.loc[[2], "z"] = -np.inf
    D = design_matrix("y ~ g * x + z", d)
    S = D.to_sparse()
    assert np.isinf(S.data).sum() == np.isinf(np.asarray(D)).sum() > 0
    assert same_sparse(S, np.asarray(D))
    s = np.ones(D.n)
    s[[0, 3]] = [np.inf, np.nan]  # non-finite scales turn exact zeros into nan
    with np.errstate(invalid="ignore"):
        assert same_sparse((s * D).to_sparse(), np.asarray(s * D))
        assert same_sparse((0 * D).to_sparse(), np.asarray(0 * D))  # 0 * inf is nan
    X = np.array([[1.0, 0.0], [np.nan, -0.0], [0.0, 2.0]])
    M = XtX.from_array(X)
    assert same_sparse(M.to_sparse(), X) and same_sparse((2 * M).to_sparse("csr"), 2 * X, "csr")
    with pytest.raises(ValueError, match="csc"):
        D.to_sparse("coo")


def test_to_sparse_int64_indices(data, monkeypatch):
    # beyond int32 the core gives int64 indices (forced here), never a dense matrix
    from XtX import _core

    D = design_matrix("y ~ g * h * x", data)
    expected = {(fmt, k): E.to_sparse(fmt) for k, E in enumerate((D, 3 * D, D[::7])) for fmt in ("csc", "csr")}
    assert expected["csc", 0].indices.dtype == np.int32
    parts = _core.sparse(D._core_design(), True)
    assert all(a.dtype == np.int64 for a in parts[:2])
    sparse = _core.sparse
    monkeypatch.setattr(_core, "sparse", lambda D, wide=False, T=1: sparse(D, True, T))

    def no_dense(*a, **k):
        raise AssertionError("to_sparse() formed the dense matrix")

    monkeypatch.setattr(XtX.Design, "to_numpy", no_dense)
    monkeypatch.setattr(XtX.Design, "_fill_rows", no_dense)
    for k, E in enumerate((D, 3 * D, D[::7])):
        for fmt in ("csc", "csr"):
            S, R = E.to_sparse(fmt), expected[fmt, k]  # scipy narrows the indices when they fit
            assert S.format == fmt and np.array_equal(S.indptr, R.indptr) and np.array_equal(S.indices, R.indices)
            assert same_bits(S.data, R.data)


def test_to_sparse_no_dense_intermediate():
    import tracemalloc

    rng = np.random.default_rng(2)
    n, L = 4000, 500
    d = pd.DataFrame({"x": rng.normal(size=n), "f": pd.Categorical(rng.integers(0, L, n), categories=range(L))})
    D = design_matrix("~ f:x", d)
    assert D.p == L + 1
    tracemalloc.start()
    S = (2 * D).to_sparse()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert S.nnz == 2 * n
    assert peak < n * D.p * 8 / 20  # the dense matrix would be 16 MB


@pytest.mark.skipif(not os.path.exists("/proc/self/clear_refs"), reason="needs Linux's peak RSS reset")
# AddressSanitizer quarantines freed blocks (up to 256 MB), so the per-column scratch of the
# column fill adds up in the peak RSS though it is freed and reused without it
@pytest.mark.skipif("asan" in os.environ.get("LD_PRELOAD", ""), reason="peak RSS under AddressSanitizer")
def test_to_sparse_scratch_is_linear_in_columns():
    # the C core's scratch (malloc, unseen by tracemalloc) for a 5000-column term was a column map per column,
    # 5000^2 ints (95 MB); now one map (xtx#c8r0). The peak RSS of the call, in a fresh process.
    code = """
import gc, numpy as np, pandas as pd, XtX
from formulaic import model_matrix
def status(key):
    return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith(key)) / 1024
L = 5000
D = model_matrix("0 + f", pd.DataFrame({"f": pd.Categorical(np.arange(2 * L) % L)}),
                 materializer=XtX.FormulaicMaterializer)
gc.collect()
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
base = status("VmRSS")
S = D.to_sparse()
assert S.shape == (2 * L, L) and S.nnz == 2 * L
print(status("VmHWM") - base)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert float(out.stdout) < 20, out.stdout


def test_to_sparse_from_row_entries_any_threads():
    # built from the rows' entries in row chunks (xtx#8mj9): the dense matrix's CSC form, bit for bit,
    # for any number of threads, with nan, inf, -0, missing levels and dense contrasts
    from XtX import _core

    rng = np.random.default_rng(8)
    n = 400  # row chunks of at least 64 rows (8192 by default): up to 3
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(size=n),
                      "g": pd.Categorical(rng.choice(list("abcd"), n)),
                      "f": pd.Categorical(rng.integers(0, 60, n), categories=range(62))})
    d.loc[[3, 100, 350], "x"] = [np.nan, np.inf, -0.0]
    d.loc[[5, 399], "z"] = [0.0, -np.inf]
    old = XtX.options()["threads"]
    old_chunk = _core.min_chunk_rows(64)
    try:
        for fo in ("~ 0 + f", "~ f:x + g", "~ C(g, contr.poly) * x + f", "~ poly(z, 2):g + x:z"):
            D = design_matrix(fo, d)
            X = np.asarray(D)
            s = rng.normal(size=D.n)
            s[::7] = 0.0
            for T in (1, 2, 3):
                XtX.options(threads=T)
                assert same_sparse(D.to_sparse(), X), (fo, T)
                with np.errstate(invalid="ignore"):
                    assert same_sparse((s * D).to_sparse(), np.asarray(s * D)), (fo, T)
                    assert same_sparse(D[::3].to_sparse(), X[::3]), (fo, T)
    finally:
        XtX.options(threads=old)
        _core.min_chunk_rows(old_chunk)


def test_to_sparse_is_linear_in_entries():
    # O(n + nnz + p), not O(n p) (xtx#8mj9): 200k rows of a 20k-level factor took 9.7 s, filling every column.
    # On 4000 rows, 5000 levels instead of 20 cost about as much; filling every column, some 100 times more.
    import time

    rng = np.random.default_rng(9)
    old = XtX.options()["threads"]

    def secs(L):
        D = design_matrix("~ 0 + f", pd.DataFrame({"f": pd.Categorical(rng.integers(0, L, 4000),
                                                                            categories=range(L))}))
        best = np.inf
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(20):
                S = D.to_sparse()
            best = min(best, time.perf_counter() - t0)
        return best, S

    try:
        XtX.options(threads=1)
        few, _ = secs(20)
        many, S = secs(5000)
    finally:
        XtX.options(threads=old)
    assert S.shape == (4000, 5000) and S.nnz == 4000 and np.all(S.data == 1.0)
    assert many < 10 * max(few, 0.005), (many, few)


def test_many_level_factor_builds_one_contrast_table():
    # the contrast table of a factor (levels x columns, dense) is built in place: no second copy (xtx#ngmt)
    import tracemalloc

    L = 1000
    d = pd.DataFrame({"x": np.arange(2.0 * L), "g": (np.arange(2 * L) % L).astype(str)})
    tracemalloc.start()
    D = design_matrix("x + g", d)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    table = L * (L - 1) * 8
    assert D.p == L + 1 and peak < 1.5 * table  # was 2.2 tables


def test_to_formulaic_default_and_repr(data):
    sub = data.iloc[50:150]
    D = design_matrix("y ~ g * k + x", sub)
    prods = numeric_products(D)  # g:k
    assert prods
    assert same_model_matrix(D.to_formulaic(), model_matrix("y ~ g * k + x", sub).rhs, prods)
    nd = data.iloc[:10]
    mm = model_matrix("y ~ g * k + x", sub).rhs
    assert same_model_matrix(design_matrix(D, nd).to_formulaic(), mm.model_spec.get_model_matrix(nd), prods)
    X = XtX.from_array(np.ones((3, 2)))
    assert X.to_formulaic("numpy").shape == (3, 2)
    with pytest.raises(ValueError):
        D.to_formulaic("polars")
    with pytest.raises(ValueError):
        D.to_formulaic("narwhals")  # pandas data
    assert "Design" in repr(D)
    assert D.T.shape == (D.p, D.n)
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")  # formulaic's model_matrix() encodes polars factors through pyarrow
    ps = to_polars(sub.assign(g=sub.g.astype(str)))
    assert same_model_matrix(design_matrix("y ~ g * k + x", ps).to_formulaic(),
                             model_matrix("y ~ g * k + x", ps).rhs, prods)


def test_errors(data):
    D = design_matrix("y ~ g + x", data)
    with pytest.raises(ValueError):
        D @ np.ones(D.p + 1)
    with pytest.raises(ValueError):
        D.T @ np.ones(D.n + 1)
    with pytest.raises(ValueError):
        quadratic_diagonal(D, np.eye(D.p + 1))
    with pytest.raises(ValueError):
        XtX.options(threads=-1)


def test_core_design_rejects_an_invalid_contrast_map():
    from XtX import _core

    codes = np.array([1, 2], dtype=np.int32)
    mapping = np.array([5, 0], dtype=np.int32)
    terms = [(0, 2, [("f", 0, codes, (mapping, 2))])]
    with pytest.raises(ValueError, match="invalid contrast map"):
        _core.Design(2, 2, terms)


def test_two_factors_with_many_levels_keep_their_tables(monkeypatch):
    """Above the bound on the tables of X'X, products with vectors, sums and diagonals use those of each term."""
    monkeypatch.setattr(XtX._core, "TABLE_CAP", 1000)
    rng = np.random.default_rng(9)
    n = 3000
    d = pd.DataFrame({"x": rng.normal(size=n), "f": pd.Categorical(rng.integers(0, 60, n)),
                      "g": pd.Categorical(rng.integers(0, 50, n))})
    D = design_matrix("~ x + f + g", d)
    X, y, w = np.asarray(D), rng.normal(size=n), rng.uniform(size=n)
    assert not D.structured
    assert D._verdict() == 2
    assert XtX.design_finite(D)
    assert XtX.design_finite(D[:, :2])
    assert design_matrix("~ f:g", d)._verdict() == 0
    assert close(D.T @ y, X.T @ y)
    assert close((w * D).T @ y, X.T @ (w * y))
    assert close(D @ np.ones(D.p), X.sum(1))
    assert close(XtX.gram_diagonal(D, weights=w), (X * X * w[:, None]).sum(0))
    assert close(D.crossprod(), X.T @ X)
    assert close(quadratic_diagonal(D, np.eye(D.p)), (X * X).sum(1))
