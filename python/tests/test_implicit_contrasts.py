"""Index maps and dense contrasts preserve the same design and its products."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb
from _roundoff import assert_within_roundoff
from formulaic import model_matrix

import XtX
from XtX import quadratic_diagonal
from XtX import _formulaic as F
from XtX import _remote_columns as RCOL


FORMULAS = [
    "y ~ x + f",
    "y ~ 0 + f",
    "y ~ f * x",
    "y ~ f:h",
    "y ~ f * h + x",
    "y ~ 0 + f:x + h",
    "y ~ C(f, contr.treatment('c')) + x",
    "y ~ C(f, contr.SAS) * h",
    "y ~ C(f, contr.sum) + h:f",  # a map and a dense table on one variable
    "y ~ C(h, contr.helmert) * f",
    "y ~ f + g + f:g + x",
]


def _frame(n=200, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "y": rng.normal(size=n), "x": rng.normal(size=n), "w": rng.uniform(0.5, 2, size=n),
        "f": rng.choice(list("abcde"), size=n), "h": rng.choice(list("uvw"), size=n),
        "g": rng.choice([f"l{i}" for i in range(40)], size=n), "id": rng.integers(0, 7, size=n),
    })


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    assert a.tobytes() == b.tobytes()


def _build(monkeypatch, implicit, *args, **kw):
    monkeypatch.setattr(F, "IMPLICIT", implicit)
    design = design_matrix(*args, **kw)
    # Resolve the lazy layout while this contrast implementation is selected.
    _ = design.columns
    return design


def _has_map(D):
    return any(c.cmap is not None for t in D._structure.terms for c in t.components)


def _check_product(got, left, right):
    assert got.dtype == np.float64
    assert_within_roundoff(got, left @ right, abs(left) @ abs(right), left.shape[1])


def _check_rows(D, X, b, V):
    _check_product(D @ b, X, b)
    q = quadratic_diagonal(D, V)
    assert q.dtype == np.float64
    assert_within_roundoff(q, ((X @ V) * X).sum(1), ((abs(X) @ abs(V)) * abs(X)).sum(1),
                           np.count_nonzero(X, axis=1)**2)


@pytest.mark.parametrize("formula", FORMULAS)
def test_local_products_match_dense_tables(monkeypatch, formula):
    d = _frame()
    A = _build(monkeypatch, True, formula, d)
    B = _build(monkeypatch, False, formula, d)
    assert _has_map(A) and not _has_map(B)
    assert A.columns == B.columns
    p = A.shape[1]
    rng = np.random.default_rng(1)
    b = rng.normal(size=(p, 3))
    V = rng.normal(size=(p, p))
    V = V @ V.T
    Y = rng.normal(size=(len(d), 2))
    w = d["w"].to_numpy()
    _same(A.to_numpy(), B.to_numpy())
    sa, sb = A.to_sparse(), B.to_sparse()
    _same(sa.indptr, sb.indptr)
    _same(sa.indices, sb.indices)
    _same(sa.data, sb.data)
    rows = rng.integers(0, len(d), 50)
    nd = d.assign(x=d["x"] + 1)
    mm = model_matrix(formula, d).rhs
    raw = mm.to_numpy(dtype=float)
    np.testing.assert_array_equal(A.to_numpy(), raw)
    X = raw.astype(np.longdouble)
    # Scaling the design rounds each entry before the Gram product.
    Z = (w[:, None] * raw).astype(np.longdouble)
    delta = (mm.model_spec.get_model_matrix(nd).to_numpy(dtype=float) - raw).astype(np.longdouble)
    keys = d["id"].to_numpy()
    for D in (A, B):
        _check_product(D.crossprod(), X.T, X)
        _check_product(D.crossprod(weights=w), X.T, w[:, None] * X)
        _check_product(D.T @ Y, X.T, Y)
        _check_product(D.sum(), X.T, np.ones(len(X)))
        _check_product((w * D).crossprod(), Z.T, Z)
        g = XtX.design_groups(D, keys)
        indicator = (g.codes[:, None] == np.arange(1, g.G + 1))
        grouped = g.T @ D
        assert grouped.dtype == np.float64
        assert_within_roundoff(grouped, indicator.T @ X, indicator.T @ abs(X), indicator.sum(0)[:, None])
        _check_rows(D, X, b, V)
        _check_rows(D[rows], X[rows], b, V)
        _check_rows(design_matrix(D, nd) - D, delta, b, V)


def test_missing_codes_match_dense_tables(monkeypatch):
    d = _frame()
    d.loc[[3, 9], "f"] = None
    A, B = _build(monkeypatch, True, "y ~ f * x", d), _build(monkeypatch, False, "y ~ f * x", d)
    assert len(A) == len(d) - 2
    _same(A.to_numpy(), B.to_numpy())
    b = np.arange(A.shape[1], dtype=float)
    X = model_matrix("y ~ f * x", d).rhs.to_numpy(dtype=np.longdouble)
    for D in (A, B):
        _check_rows(D, X, b, np.diag(b))
        _check_product(D.crossprod(), X.T, X)


def test_many_levels_take_no_table(monkeypatch):
    # a factor of L levels holds L ints, not an L x (L - 1) table
    L = 500
    d = pd.DataFrame({"y": np.arange(2.0 * L), "g": (np.arange(2 * L) % L).astype(str)})
    D = _build(monkeypatch, True, "y ~ g", d)
    (c,) = [c for t in D._structure.terms for c in t.components]
    assert c.contrast is None and c.cmap.nbytes == 4 * L
    y = d["y"].to_numpy()
    expected = np.r_[y.sum(), d.groupby("g")["y"].sum().to_numpy()[1:]]
    for design in (D, _build(monkeypatch, False, "y ~ g", d)):
        np.testing.assert_array_equal(design.T @ y, expected)


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("SET threads = 1")  # (sums in a fixed order)
    c.register("__t", _frame(400, 5))
    c.execute("CREATE TABLE d AS SELECT * FROM __t")
    yield c
    c.close()


@pytest.mark.parametrize("formula", [f for f in FORMULAS if "C(" not in f])
def test_remote_products_match_dense_tables(monkeypatch, con, formula):
    A = _build(monkeypatch, True, formula, con, table="d")
    B = _build(monkeypatch, False, formula, con, table="d")
    assert _has_map(A) and not _has_map(B)
    _same(A.crossprod(), B.crossprod())
    _same(A.crossprod(weights="w"), B.crossprod(weights="w"))
    _same(A.T @ "y", B.T @ "y")
    _same(XtX.design_statistic(A, "sum", weights="w"), XtX.design_statistic(B, "sum", weights="w"))
    b = np.random.default_rng(2).normal(size=(A.p, 2))
    assert RCOL.predict_sql(A, b) == RCOL.predict_sql(B, b)
    sel = np.zeros((A.p, 1))
    sel[1, 0] = 1.0
    assert RCOL.predict_sql(A, sel) == RCOL.predict_sql(B, sel)
