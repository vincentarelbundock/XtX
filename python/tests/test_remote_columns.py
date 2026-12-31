"""Lazy columns of remote designs: D @ b, row sums, quadratic_diagonal, arithmetic (XtX._remote_columns)."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX import quadratic_diagonal
from test_remote import FORMULAS, _frame, _load, _same

duckdb = pytest.importorskip("duckdb")
from XtX._remote_columns import RemoteColumn  # noqa: E402


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _setup(con, formula, na=False):
    d = _frame(na=na)
    d["id"] = np.arange(len(d))
    df = _load(con, d)
    D = design_matrix(formula, con, table="d")
    E = design_matrix(formula, df)
    return df, D, E


def _by_id(col, df, E, **kw):
    """The values of a column in the order of the in-memory design's rows."""
    out = col.to_frame(keep="id")
    idx = df.loc[E.index, "id"].to_numpy()
    return out.set_index("id").loc[idx].iloc[:, 0].to_numpy()


@pytest.mark.parametrize("formula", FORMULAS)
def test_mult_matches_memory(con, formula):
    df, D, E = _setup(con, formula)
    rng = np.random.default_rng(3)
    b = rng.normal(size=D.p)
    c = D @ b
    assert isinstance(c, RemoteColumn) and c.shape == (D.n,)
    _same(_by_id(c, df, E), E @ b)
    B = rng.normal(size=(D.p, 3))
    C = D @ B
    assert C.shape == (D.n, 3)
    out = C.to_frame(keep="id", nm=["a", "b", "c"]).set_index("id").loc[df.loc[E.index, "id"]]
    _same(out.to_numpy(), E @ B)
    _same(np.sort(np.asarray(C[:, 1])), np.sort((E @ B)[:, 1]))


@pytest.mark.parametrize("formula", ["y ~ f * x", "y ~ f + h + x", "y ~ x + z", "y ~ C(k) + lg"])
def test_rows_and_quad(con, formula):
    df, D, E = _setup(con, formula)
    _same(_by_id(D.sum(axis=1), df, E), E.sum(axis=1))
    _same(_by_id(D.mean(axis=1), df, E), E.mean(axis=1))
    rng = np.random.default_rng(5)
    A = rng.normal(size=(D.p, D.p))
    for V in (A @ A.T, A, A @ A.T - 3 * np.eye(D.p), np.zeros((D.p, D.p))):
        q = quadratic_diagonal(D, V)
        assert isinstance(q, RemoteColumn)
        _same(_by_id(q, df, E), quadratic_diagonal(E, V), rtol=1e-10)


def test_reduction_axes_match_memory(con):
    # remote and local designs share the axis and weights validation (TODO A2)
    df, D, E = _setup(con, "y ~ f * x")
    w = df.loc[E.index, "w"].to_numpy()
    for axis in (1, -1, np.int64(1)):
        _same(_by_id(D.sum(axis=axis), df, E), E.sum(axis=axis))
        _same(_by_id(D.mean(axis=axis), df, E), E.mean(axis=axis))
    for axis in (0, -2, np.int32(0)):
        _same(D.sum(axis=axis), E.sum(axis=axis))
        _same(D.mean(axis=axis, weights="w"), E.mean(axis=axis, weights=w))
    for M, wt in ((D, "w"), (E, w)):
        for f in (M.sum, M.mean):
            with pytest.raises(ValueError, match="column reductions"):
                f(axis=1, weights=wt)
            with pytest.raises(ValueError, match="column reductions"):
                f(axis=-1, weights=wt)
            for bad in (True, False, 1.0, "1", None):
                with pytest.raises(TypeError, match="integer"):
                    f(axis=bad)
            for bad in (2, -3):
                with pytest.raises(ValueError, match="out of bounds"):
                    f(axis=bad)
    with pytest.raises(NotImplementedError, match="in memory"):
        D.to_sparse()


def test_unsupported_raise_not_implemented(con):
    # xtx#jqyb: every unsupported operation has an error of its own (np.asarray() gave a 0-d object array,
    # design_finite() a bare TypeError from float())
    df, D, E = _setup(con, "y ~ f * x")
    designs = (D, 2 * D, D.column("w") * D, D.filter(D.column("x") > 0), -D.filter(D.column("x") > 0))
    for M in designs:
        for f in (np.asarray, np.array, lambda M: np.dot(M, np.ones(M.p)), lambda M: np.asarray(M.T)):
            with pytest.raises(NotImplementedError, match="in memory"):
                f(M)
        with pytest.raises(NotImplementedError, match="in memory"):
            M.to_sparse()
        with pytest.raises(NotImplementedError, match="design_finite"):
            XtX.design_finite(M)
        for key in (slice(0, 3), [0, 1], 0, np.arange(3) > 0):
            with pytest.raises(NotImplementedError, match="by a condition"):
                M[key]
        for other in (M, D, E):
            with pytest.raises(NotImplementedError, match="in memory"):
                M - other
            with pytest.raises(NotImplementedError, match="in memory"):
                M + other
        np.testing.assert_allclose((1.0 - M).sum(axis=0), M.n - M.sum(axis=0), atol=1e-10)
        np.testing.assert_allclose(M[:, [0, 1]].sum(axis=0), M.sum(axis=0)[:2], atol=1e-10)
        with pytest.raises(TypeError):
            iter(M)
    g = XtX.design_groups(D, "f")
    for G in (g, g.T):
        with pytest.raises(NotImplementedError, match="in memory"):
            np.asarray(G)
    with pytest.raises(NotImplementedError, match="in memory"):
        XtX.qr(g)
    # a remote column converts on purpose: it reads its values
    y = D.column("y")
    assert np.asarray(y).shape == (D.n,) and np.asarray(y, dtype=np.float32).dtype == np.float32
    assert XtX.design_finite(y)


def test_arithmetic_and_ufuncs(con):
    df, D, E = _setup(con, "y ~ f * x + h")
    b = np.linspace(-0.5, 0.5, D.p)
    eta, eta_m = D @ b, E @ b
    y = D.column("y")
    got = (y - np.exp(eta) * 2 + eta ** 2 / 3 - abs(eta) + np.sqrt(abs(eta)) + 1 / (1 + eta ** 2)
           + np.log(np.exp(eta)) - (-eta) + 2 ** eta)
    want = (df.loc[E.index, "y"].to_numpy() - np.exp(eta_m) * 2 + eta_m ** 2 / 3 - np.abs(eta_m)
            + np.sqrt(np.abs(eta_m)) + 1 / (1 + eta_m ** 2) + np.log(np.exp(eta_m)) + eta_m + 2 ** eta_m)
    _same(_by_id(got, df, E), want)
    # two products of the same design, a numpy scalar, a matrix column against a vector column
    z = (D @ b[::-1]) * np.float64(0.5) + (D @ np.ones(D.p))
    _same(_by_id(z, df, E), (E @ b[::-1]) * 0.5 + E @ np.ones(D.p))
    M = (D @ np.column_stack([b, b[::-1]])) - eta
    assert M.shape == (D.n, 2)
    # log at zero and below, as R
    z0 = D.column("x") * 0
    assert np.all(np.isneginf(np.log(z0).to_numpy()))
    assert np.all(np.isnan(np.log(z0 - 1).to_numpy()))


def test_lazy_and_errors(con):
    df, D, E = _setup(con, "y ~ f + x")
    assert D.p == E.p  # resolve factor levels before measuring column operations
    n = len(D._log)
    c = (D @ np.ones(D.p)) * 2 + 1
    s = repr(c)
    assert "RemoteColumn" in s and c.sql.startswith("SELECT")
    assert len(D._log) == n  # nothing was read
    np.asarray(c)
    assert len(D._log) == n + 1  # one query
    with pytest.raises(TypeError):
        c + np.ones(D.n)
    with pytest.raises(TypeError):
        bool(c < 1)  # (a comparison is a column: no truth value)
    with pytest.raises(IndexError):
        c[0]
    with pytest.raises(ValueError):
        D @ np.ones(D.p + 1)
    with pytest.raises(ValueError):
        D @ np.array([np.nan] * D.p)
    with pytest.raises(ValueError):
        quadratic_diagonal(D, np.eye(D.p + 1))
    D2 = design_matrix("y ~ f + x", con, table="d")
    with pytest.raises(ValueError):
        c + D2 @ np.ones(D2.p)


def test_compute_projection(con):
    df, D, E = _setup(con, "y ~ f * x")
    b = np.linspace(0, 1, D.p)
    eta = (D @ b).compute()
    both = eta * eta + (D @ np.ones(D.p))
    assert "__xtx_f" in both.sql
    _same(_by_id(both, df, E), (E @ b) ** 2 + E.sum(axis=1))


def test_missing_values_and_filter(con):
    df, D, E = _setup(con, "y ~ f * x", na=True)
    assert D.n < len(df)
    b = np.arange(D.p) / 7
    c = D @ b
    assert len(c.to_numpy()) == D.n
    _same(_by_id(c, df, E), E @ b)
    # a missing value of the data in a column read by the expression is NaN
    d = D.column("x") / D.column("x")
    assert np.all(d.to_numpy() == 1)


def test_enum_and_text_levels(con):
    d = _frame()
    d["id"] = np.arange(len(d))
    con.register("__t", d)
    con.execute("CREATE TYPE lv AS ENUM ('a','b','c','d')")
    con.execute("CREATE TABLE e AS SELECT * REPLACE (CAST(f AS lv) AS f) FROM __t")
    D = design_matrix("y ~ f * x", con, table="e")
    E = design_matrix("y ~ f * x", con.execute("SELECT * FROM e").df())
    b = np.arange(D.p) / 5
    _same(np.sort(np.asarray(D @ b)), np.sort(E @ b))


# the statement R sends for D %*% b on `~ x + z` of a table `d` (the same description), but for the quotes of XtX's own names
R_MULT = ("SELECT CAST((s.__xtx_pNODE_1) AS DOUBLE) AS c1 FROM (SELECT s.*, CAST('0.10000000000000001' AS DOUBLE) + "
          "(CAST(s.\"x\" AS DOUBLE)) * CAST('0.20000000000000001' AS DOUBLE) + (CAST(s.\"z\" AS DOUBLE)) * "
          "CAST('0.29999999999999999' AS DOUBLE) AS __xtx_pNODE_1 FROM (SELECT * FROM \"d\") AS s) AS s WHERE "
          "(((CAST(s.\"x\" AS DOUBLE)) IS NOT NULL AND NOT isnan(CAST(s.\"x\" AS DOUBLE)))) AND "
          "(((CAST(s.\"z\" AS DOUBLE)) IS NOT NULL AND NOT isnan(CAST(s.\"z\" AS DOUBLE))))")


def test_statement_is_rs(con):
    _load(con, _frame())
    D = design_matrix("~ x + z", con, table="d")
    sql = (D @ np.array([0.1, 0.2, 0.3])).sql
    import re

    node = re.search(r"__xtx_p([0-9a-f]{8})_1", sql).group(1)
    assert re.sub(r'"(__xtx_\w+|c1)"', r"\1", sql).replace('"memory"."main".', "") == R_MULT.replace("NODE", node)


def test_remote_quadratic_extreme_diagonal(con):
    con.execute("CREATE TABLE tiny AS SELECT 0.1::DOUBLE AS x, 0.1::DOUBLE AS y")
    D = design_matrix("0 + x + y", con, table="tiny")
    q = quadratic_diagonal(D, np.diag([1e308, -1e308]))
    np.testing.assert_array_equal(np.asarray(q), [0.])
    q = quadratic_diagonal(D, 1e308 * np.array([[1., -1.], [-1., 1.]]))
    np.testing.assert_allclose(np.asarray(q), [0.], atol=1e-12)


@pytest.mark.parametrize("formula", ["~ z + x", "~ big + rate", "~ big + I(big**2) + rate", "~ sec + z"])
def test_quadratic_diagonal_units(con, formula):
    # variables of very different sizes: eigenvectors of V itself lose the small variances
    r = np.random.default_rng(1)
    n = 200
    d = pd.DataFrame({"i": np.arange(n), "z": r.normal(size=n), "x": r.normal(size=n), "big": np.exp(r.normal(size=n) + 27),
                      "rate": r.uniform(0, 1e-4, n), "sec": 1.7e9 + r.integers(0, 10**6, n)})
    con.execute("CREATE OR REPLACE TABLE units AS SELECT * FROM d")
    D = design_matrix(formula, d)
    Ri = np.linalg.inv(np.linalg.qr(np.asarray(D), mode="r"))
    want = np.sum((np.asarray(D) @ Ri)**2, axis=1)
    got = quadratic_diagonal(design_matrix(formula, con, table="units"), Ri @ Ri.T)
    got = got.to_frame(keep="i").set_index("i").sort_index().to_numpy()[:, 0]
    np.testing.assert_allclose(got, want, rtol=1e-6)


@pytest.mark.parametrize("V", [[[1e300, 1e300], [1e300, 1e300]], [[0, 1], [1, 0]], [[1e-320, 1], [1, 2]], [[0, 0], [0, 0]]])
def test_quadratic_diagonal_limits(con, V):
    d = pd.DataFrame({"i": [0, 1, 2], "x": [1., 2., -3.]})
    con.execute("CREATE OR REPLACE TABLE lim AS SELECT * FROM d")
    X = np.column_stack([np.ones(3), d.x])
    got = quadratic_diagonal(design_matrix("~ x", con, table="lim"), np.array(V, dtype=float))
    got = got.to_frame(keep="i").set_index("i").sort_index().to_numpy()[:, 0]
    np.testing.assert_allclose(got, np.sum((X @ V) * X, axis=1), rtol=1e-12)


def test_powers_of_the_infinities():
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT i, v::DOUBLE AS v FROM (VALUES (0, '-inf'), (1, '-4'), (2, '0'), (3, '9'), "
                "(4, 'inf')) AS t(i, v)")
    D = design_matrix("~ 1", con, table="d")
    v = np.array([-np.inf, -4, 0, 9, np.inf])
    for p in (0.5, 0, 2, 3, -1):
        got = (D.column("v") ** p).to_frame(keep="i").sort_values("i").iloc[:, -1]
        with np.errstate(invalid="ignore", divide="ignore"):
            np.testing.assert_array_equal(got, v ** p, err_msg=str(p))


def test_prediction_and_selector_own_their_values(con):
    df, D, E = _setup(con, "y ~ f * x")
    ids = df.loc[E.index, "id"]
    B = np.asfortranarray(np.arange(D.p * 2, dtype=float).reshape(D.p, 2))
    expected = E @ B
    predictions = D @ B
    B[:] = 0
    got = predictions.to_frame(keep="id", nm=["a", "b"]).set_index("id").loc[ids].to_numpy()
    np.testing.assert_allclose(got, expected)
    selected = XtX.column_stack([D]).to_frame(keep="id", nm=list(D.columns))
    np.testing.assert_allclose(selected.set_index("id").loc[ids].to_numpy(), E @ np.eye(D.p))


@pytest.mark.parametrize("formula", ["~ x + f", "~ x + g", "~ f * g + x", "~ C(k) + x", "~ 0 + g:x"])
def test_new_level_in_the_rows_of_a_column(formula):
    """D @ b, as the products: a level that the table did not have is an error, and not the reference level or NaN."""
    n = 60
    d = pd.DataFrame({"id": range(n), "x": np.linspace(-1, 1, n), "f": list("ab") * 30, "k": np.arange(n) % 3,
                      "g": [f"l{i % 20}" for i in range(n)]})
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM d")
        D = design_matrix(formula, con.table("d"))
        E = np.asarray(design_matrix(formula, d))
        b = np.arange(1., D.p + 1)
        uses = [lambda D: D @ b, lambda D: D @ np.eye(D.p)[:, -1:], lambda D: D.sum(axis=1),
                lambda D: XtX.quadratic_diagonal(D, np.eye(D.p))]
        # not in the rows of the design: `x` is missing, or the filter leaves the row out
        con.execute("UPDATE d SET f = 'new', g = 'new', k = 99, x = NULL WHERE id = 7")
        np.testing.assert_allclose((D @ b).to_frame("id").sort_values("id")[".fitted"], np.delete(E @ b, 7))
        con.execute("UPDATE d SET f = 'it''s', g = 'it''s', k = 99 WHERE id = 8")
        F = D.filter(D.column("id") > 8)
        np.testing.assert_allclose((F @ b).sum(), (E @ b)[9:].sum())
        for use in uses:
            for read in (np.asarray, np.sum):
                with pytest.raises(ValueError, match="has the value (\"it's\"|'99'), which is not one of its levels"):
                    read(use(D))
