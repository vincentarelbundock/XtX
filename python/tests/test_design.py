import warnings

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX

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
    D = XtX.design_matrix(formula, data)
    mm = model_matrix(formula, data).rhs
    assert D.columns == list(mm.columns)
    assert same_bits(np.asarray(D), mm.to_numpy(dtype=np.float64))
    assert D._structure is not None


@pytest.mark.parametrize("formula", FORMULAS)
def test_products_match_dense(data, formula):
    D = XtX.design_matrix(formula, data)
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
    assert close(XtX.quadratic_diagonal(D, V), np.sum((X @ V) * X, axis=1))
    groups = pd.DataFrame(X).groupby(data.h.to_numpy()).sum()
    assert close(XtX.design_statistic(D, by=data.h).to_numpy(), groups.to_numpy())
    m = XtX.design_moments(D, y, weights=w)
    assert close(m["xtx"], X.T @ (X * w[:, None]))
    assert close(m["xty"], X.T @ (w * y))
    assert close(m["yty"], np.sum(w * y * y))
    zbar = np.sum(w * y) / np.sum(w)
    assert close(m["tss"], np.sum(w * (y - zbar) ** 2))


def test_threads_give_identical_results(data):
    D = XtX.design_matrix("y ~ g * h * x + poly(z, 2)", data)
    V = np.eye(D.p)
    old = XtX.threads()
    try:
        XtX.threads(1)
        a = (D.crossprod(), D.T @ data.y.to_numpy(), XtX.quadratic_diagonal(D, V))
        XtX.threads(4)
        b = (D.crossprod(), D.T @ data.y.to_numpy(), XtX.quadratic_diagonal(D, V))
    finally:
        XtX.threads(old)
    for u, v in zip(a, b):
        assert same_bits(u, v)


def test_new_data_uses_training_state(data):
    f = "y ~ poly(x, 2) * g + center(z):h"
    D = XtX.design_matrix(f, data)
    mm = model_matrix(f, data).rhs
    new = data.iloc[:80]
    new = new[new.g != "a"]
    D2 = D.with_data(new)
    assert same_bits(np.asarray(D2), mm.model_spec.get_model_matrix(new).to_numpy(dtype=np.float64))
    assert D2.columns == D.columns
    D3 = XtX.design_matrix(D, new)
    assert same_bits(np.asarray(D3), np.asarray(D2))


def test_unseen_levels_are_zero_rows(data):
    f = "y ~ g * x + C(h, contr.sum):z"
    D = XtX.design_matrix(f, data)
    mm = model_matrix(f, data).rhs
    new = data.iloc[:30].copy()
    new["h"] = new["h"].astype(object)
    new["g"] = new["g"].astype(object)
    new.loc[new.index[0], "g"] = "zzz"
    new.loc[new.index[2], "h"] = "Q"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D2 = D.with_data(new)
        X2 = mm.model_spec.get_model_matrix(new).to_numpy(dtype=np.float64)
    assert same_bits(np.asarray(D2), X2)
    assert close(D2.crossprod(), X2.T @ X2)


def test_missing_values_dropped_like_formulaic(data):
    d = data.copy()
    d.loc[5, "x"] = np.nan
    d["h"] = d["h"].astype(object)
    d.loc[9, "h"] = None
    D = XtX.design_matrix("y ~ h * x", d)
    mm = model_matrix("y ~ h * x", d).rhs
    assert D.shape == mm.shape
    assert list(D.index) == list(mm.index)
    assert same_bits(np.asarray(D), mm.to_numpy(dtype=np.float64))


def test_non_finite_values_take_the_dense_path(data):
    d = data.copy()
    d.loc[3, "x"] = np.inf
    d.loc[4, "z"] = np.nan
    D = XtX.design_matrix("y ~ g * x + z", d, na_action="ignore")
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
    assert XtX.design_finite(XtX.design_matrix("y ~ g * x", data))
    d = data.copy()
    d.loc[0, "x"] = 1e200
    D = XtX.design_matrix("y ~ x:z:u", d)
    assert XtX.design_finite(D) == bool(np.all(np.isfinite(np.asarray(D))))


def test_statistics(data):
    D = XtX.design_matrix("y ~ g + x", data)
    X = np.asarray(D)
    w = data.w.to_numpy()
    s = XtX.design_statistic(D)
    assert list(s.index) == D.columns
    assert close(s.to_numpy(), X.sum(axis=0))
    m = XtX.design_statistic(D, "mean", weights=w)
    assert close(m.to_numpy(), (w @ X) / w.sum())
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
    D = XtX.design_matrix(X)
    assert not D.structured
    assert close(D.crossprod(), X.T @ X)
    assert close(D @ np.ones(4), X.sum(axis=1))
    assert close(XtX.quadratic_diagonal(D, np.eye(4)), np.sum(X * X, axis=1))
    assert close(XtX.quadratic_diagonal(X, np.eye(4)), np.sum(X * X, axis=1))


def test_polars(data):
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    d = pl.from_pandas(data.assign(g=data.g.astype(str)))
    f = "y ~ g * x + h"
    D = XtX.design_matrix(f, d)
    mm = model_matrix(f, d).rhs
    assert D.columns == list(mm.columns)
    assert same_bits(np.asarray(D), np.asarray(mm.to_numpy(), dtype=np.float64))
    assert D.structured


def same_model_matrix(a, b):
    """Two formulaic ModelMatrix objects: same type, dtypes, names, index,
    values (bit for bit) and model spec output."""
    wa, wb = a.__wrapped__, b.__wrapped__
    assert type(wa) is type(wb)
    assert a.model_spec.output == b.model_spec.output
    assert list(a.model_spec.column_names) == list(b.model_spec.column_names)
    if hasattr(wa, "schema"):  # polars
        assert wa.columns == wb.columns and wa.schema == wb.schema
        assert same_bits(wa.to_numpy().astype(np.float64), wb.to_numpy().astype(np.float64))
    elif isinstance(wa, pd.DataFrame):
        assert list(wa.columns) == list(wb.columns)
        assert list(wa.dtypes) == list(wb.dtypes)
        assert wa.index.equals(wb.index)
        assert same_bits(wa.to_numpy(dtype=np.float64), wb.to_numpy(dtype=np.float64))
    else:
        assert wa.dtype == wb.dtype
        if hasattr(wa, "toarray"):
            wa, wb = wa.toarray(), wb.toarray()
        assert same_bits(wa, wb)
    return True


# integer and boolean variables: formulaic keeps integer dtypes
INT_FORMULAS = ["y ~ k", "y ~ 0 + k", "y ~ 0 + k:b", "y ~ k * g", "y ~ 0 + k:g", "y ~ 0 + b", "y ~ I(k * 2) + center(k)"]


@pytest.mark.parametrize("output", ["pandas", "numpy", "sparse"])
@pytest.mark.parametrize("formula", FORMULAS + INT_FORMULAS)
def test_to_formulaic(data, formula, output):
    D = XtX.design_matrix(formula, data)
    assert same_model_matrix(D.to_formulaic(output), model_matrix(formula, data, output=output).rhs)


@pytest.mark.parametrize("output", ["narwhals", "pandas", "numpy", "sparse"])
@pytest.mark.parametrize("formula", FORMULAS + INT_FORMULAS)
def test_to_formulaic_polars(data, formula, output):
    pl = pytest.importorskip("polars")
    ps = pl.from_pandas(data.assign(g=data.g.astype(str)))
    D = XtX.design_matrix(formula, ps)
    assert same_model_matrix(D.to_formulaic(output), model_matrix(formula, ps, output=output).rhs)


def same_sparse(S, X, fmt="csc"):
    """S is scipy.sparse's matrix of X, bit for bit (+0 and -0 left out, nan and inf kept)."""
    import scipy.sparse

    R = (scipy.sparse.csc_matrix if fmt == "csc" else scipy.sparse.csr_matrix)(np.asarray(X, dtype=np.float64))
    return (scipy.sparse.issparse(S) and S.format == fmt and S.dtype == np.float64 and S.shape == R.shape
            and np.array_equal(S.indptr, R.indptr) and np.array_equal(S.indices, R.indices)
            and same_bits(S.data, R.data))


@pytest.mark.parametrize("formula", FORMULAS[::2] + ["y ~ g * h * x", "y ~ g:x:z"])
def test_to_sparse(data, formula):
    D = XtX.design_matrix(formula, data)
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
    D = XtX.design_matrix("y ~ g * x + z", d)
    S = D.to_sparse()
    assert np.isinf(S.data).sum() == np.isinf(np.asarray(D)).sum() > 0
    assert same_sparse(S, np.asarray(D))
    s = np.ones(D.n)
    s[[0, 3]] = [np.inf, np.nan]  # non-finite scales turn exact zeros into nan
    with np.errstate(invalid="ignore"):
        assert same_sparse((s * D).to_sparse(), np.asarray(s * D))
        assert same_sparse((0 * D).to_sparse(), np.asarray(0 * D))  # 0 * inf is nan
    X = np.array([[1.0, 0.0], [np.nan, -0.0], [0.0, 2.0]])
    M = XtX.design_matrix(X)
    assert same_sparse(M.to_sparse(), X) and same_sparse((2 * M).to_sparse("csr"), 2 * X, "csr")
    with pytest.raises(ValueError, match="csc"):
        D.to_sparse("coo")


def test_to_sparse_int64_indices(data, monkeypatch):
    # beyond int32 the core gives int64 indices (forced here), never a dense matrix
    from XtX import _core

    D = XtX.design_matrix("y ~ g * h * x", data)
    expected = {(fmt, k): E.to_sparse(fmt) for k, E in enumerate((D, 3 * D, D[::7])) for fmt in ("csc", "csr")}
    assert expected["csc", 0].indices.dtype == np.int32
    parts = _core.sparse(D.n, D.p, D._core_terms(), True)
    assert all(a.dtype == np.int64 for a in parts[:2])
    sparse = _core.sparse
    monkeypatch.setattr(_core, "sparse", lambda n, p, terms: sparse(n, p, terms, True))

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
    n, L = 20000, 500
    d = pd.DataFrame({"x": rng.normal(size=n), "f": pd.Categorical(rng.integers(0, L, n))})
    D = XtX.design_matrix("~ f:x", d)
    assert D.p == L + 1
    tracemalloc.start()
    S = (2 * D).to_sparse()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert S.nnz == 2 * n
    assert peak < n * D.p * 8 / 20  # the dense matrix would be 80 MB


def test_to_formulaic_default_and_repr(data):
    sub = data.iloc[50:150]
    D = XtX.design_matrix("y ~ g * k + x", sub)
    assert same_model_matrix(D.to_formulaic(), model_matrix("y ~ g * k + x", sub).rhs)
    nd = data.iloc[:10]
    mm = model_matrix("y ~ g * k + x", sub).rhs
    assert same_model_matrix(D.with_data(nd).to_formulaic(), mm.model_spec.get_model_matrix(nd))
    pl = pytest.importorskip("polars")
    ps = pl.from_pandas(sub.assign(g=sub.g.astype(str)))
    assert same_model_matrix(XtX.design_matrix("y ~ g * k + x", ps).to_formulaic(),
                             model_matrix("y ~ g * k + x", ps).rhs)
    X = XtX.design_matrix(np.ones((3, 2)))
    assert X.to_formulaic("numpy").shape == (3, 2)
    with pytest.raises(ValueError):
        D.to_formulaic("polars")
    with pytest.raises(ValueError):
        D.to_formulaic("narwhals")  # pandas data
    assert "Design" in repr(D)
    assert D.T.shape == (D.p, D.n)


def test_errors(data):
    D = XtX.design_matrix("y ~ g + x", data)
    with pytest.raises(ValueError):
        D @ np.ones(D.p + 1)
    with pytest.raises(ValueError):
        D.T @ np.ones(D.n + 1)
    with pytest.raises(ValueError):
        XtX.quadratic_diagonal(D, np.eye(D.p + 1))
    with pytest.raises(ValueError):
        XtX.threads(-1)


def test_core_errors_raise():
    from XtX import _core

    with pytest.raises(RuntimeError, match="invalid selected coefficient"):
        _core.selection_mode(np.ones(4), 2, np.array([5, 0], dtype=np.int32), np.ones(2))


def test_design_moments_zero_and_tiny_weights():
    # the centered sum of squares: a finite response of zero weight adds nothing (its squared deviation may
    # overflow), a tiny weight its representable weighted square, also where the square underflows
    D = XtX.design_matrix(np.ones((3, 1)))
    m = XtX.design_moments(D, [1., 3., 1e200], weights=[1., 1., 0.])
    assert (m["yty"], m["tss"]) == (10.0, 2.0)
    m2 = XtX.design_moments(XtX.design_matrix(np.ones((2, 1))), [1., 3.], weights=[1., 1.])
    for k in m:
        assert np.array_equal(m[k], m2[k])
    assert np.isclose(XtX.design_moments(D, [1., 3., 1e200], weights=[1., 1., 1e-300])["tss"], 1e100, rtol=1e-14, atol=0)
    D2 = XtX.design_matrix(np.ones((2, 1)))
    assert np.isclose(XtX.design_moments(D2, [-1e-200, 1e-200], weights=[1e300, 1e300])["tss"], 2e-100, rtol=1e-14, atol=0)
    # a deviation z - zbar that overflows: 0 at zero weight, and with a tiny weight 4 (w h) h, h = z/2 - zbar/2
    assert XtX.design_moments(D2, [1e308, -1e308], weights=[1., 0.])["tss"] == 0.0
    t = 2.0**-1070
    assert np.isclose(XtX.design_moments(D2, [1e308, -1e308], weights=[1., t])["tss"], 4 * ((t * 1e308) * 1e308),
                      rtol=1e-14, atol=0)
    # non-finite or missing responses, and a zero total weight, stay NaN
    assert np.isnan(XtX.design_moments(D, [1., 3., np.inf], weights=[1., 1., 0.])["tss"])
    assert np.isnan(XtX.design_moments(D, [1., 3., np.nan], weights=[1., 1., 0.])["tss"])
    assert np.isnan(XtX.design_moments(D, [1., 3., 5.], weights=[0., 0., 0.])["tss"])
