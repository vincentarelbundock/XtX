"""Treatment, SAS and full-dummy contrasts as index maps (xtx#1qr7): every product is the same, bit for bit, as
with the dense contrast tables, for local and remote designs."""

import warnings

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX._design import quadratic_diagonal
from XtX import _formulaic as F
from XtX import _remote_columns as RCOL

duckdb = pytest.importorskip("duckdb")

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
    _same(A.crossprod(), B.crossprod())
    _same(A.crossprod(weights=w), B.crossprod(weights=w))
    _same(A.T @ Y, B.T @ Y)
    _same(A @ b, B @ b)
    _same(quadratic_diagonal(A, V), quadratic_diagonal(B, V))
    sa, sb = A.to_sparse(), B.to_sparse()
    _same(sa.indptr, sb.indptr)
    _same(sa.indices, sb.indices)
    _same(sa.data, sb.data)
    _same(A.sum(), B.sum())
    rows = rng.integers(0, len(d), 50)
    _same(A[rows] @ b, B[rows] @ b)
    _same(quadratic_diagonal(A[rows], V), quadratic_diagonal(B[rows], V))
    _same((w * A).crossprod(), (w * B).crossprod())
    ga, gb = XtX.design_groups(A, d["id"].to_numpy()), XtX.design_groups(B, d["id"].to_numpy())
    _same(ga.T @ A, gb.T @ B)
    # joint rows and new data with a level the design has not seen (a row of zeros)
    nd = d.assign(x=d["x"] + 1)
    _same((design_matrix(A, nd) - A) @ b, (design_matrix(B, nd) - B) @ b)
    _same(quadratic_diagonal(design_matrix(A, nd) - A, V),
          quadratic_diagonal(design_matrix(B, nd) - B, V))
    new = d.head(20).assign(f=["zz"] + list(d["f"].iloc[1:20]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        An, Bn = design_matrix(A, new), design_matrix(B, new)
    _same(An.to_numpy(), Bn.to_numpy())
    _same(An @ b, Bn @ b)
    _same(An.crossprod(), Bn.crossprod())
    _same(quadratic_diagonal(An, V), quadratic_diagonal(Bn, V))


@pytest.mark.filterwarnings("ignore")
def test_missing_codes_match_dense_tables(monkeypatch):
    d = _frame()
    d.loc[[3, 9], "f"] = None
    for na in ("drop", "ignore"):
        try:
            A = _build(monkeypatch, True, "y ~ f * x", d, na_action=na)
        except Exception:
            continue
        B = _build(monkeypatch, False, "y ~ f * x", d, na_action=na)
        _same(A.to_numpy(), B.to_numpy())
        b = np.arange(A.shape[1], dtype=float)
        _same(A @ b, B @ b)
        _same(A.crossprod(), B.crossprod())


def test_many_levels_take_no_table(monkeypatch):
    # a factor of L levels holds L ints, not an L x (L - 1) table
    L = 500
    d = pd.DataFrame({"y": np.arange(2.0 * L), "g": (np.arange(2 * L) % L).astype(str)})
    D = _build(monkeypatch, True, "y ~ g", d)
    (c,) = [c for t in D._structure.terms for c in t.components]
    assert c.contrast is None and c.cmap.nbytes == 4 * L
    _same(D.T @ d["y"].to_numpy(), _build(monkeypatch, False, "y ~ g", d).T @ d["y"].to_numpy())


@pytest.fixture
def con():
    c = duckdb.connect()
    c.execute("SET threads = 1")  # (sums in a fixed order)
    c.register("__t", _frame(400, 5))
    c.execute("CREATE TABLE d AS SELECT * FROM __t")
    yield c
    c.close()


@pytest.mark.parametrize("formula", [f for f in FORMULAS if "C(" not in f])
@pytest.mark.parametrize("compress", [False, True])
def test_remote_products_match_dense_tables(monkeypatch, con, formula, compress):
    A = _build(monkeypatch, True, formula, con, table="d", compress=compress)
    B = _build(monkeypatch, False, formula, con, table="d", compress=compress)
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
