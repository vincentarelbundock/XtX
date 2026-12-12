"""Comparisons, Boolean columns, np.maximum/np.minimum, XtX.where and summaries of remote columns (xtx#8hpj): NumPy's
rules on the values that to_numpy() reads (NULL read as NaN)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from test_remote import _frame, _load, _same

duckdb = pytest.importorskip("duckdb")
from XtX._remote_columns import RemoteColumn  # noqa: E402

NAN = float("nan")
INF = float("inf")


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


@pytest.fixture
def odd(con):
    """A table with NULL, NaN and infinities in `a` and `b` (rows kept by `y ~ 1`), and its design."""
    a = [1.0, None, NAN, INF, -INF, 2.0, 0.0, -1.5, 3.0, None, 2.0, 5.0]
    b = [2.0, 1.0, 1.0, INF, 0.0, NAN, None, -1.5, INF, None, 2.0, -INF]
    d = pd.DataFrame({"id": np.arange(len(a)), "y": 1.0, "a": a, "b": b})
    con.execute("CREATE TABLE t AS SELECT id, y, CAST(a AS DOUBLE) AS a, CAST(b AS DOUBLE) AS b FROM d")
    # (pandas reads None as NaN; DuckDB keeps it as NULL, and NaN as NaN)
    con.execute("UPDATE t SET a = 'NaN'::DOUBLE WHERE id = 2")
    con.execute("UPDATE t SET b = 'NaN'::DOUBLE WHERE id = 5")
    assert con.execute("SELECT COUNT(*) FROM t WHERE a IS NULL").fetchone()[0] == 2
    assert con.execute("SELECT COUNT(*) FROM t WHERE isnan(a)").fetchone()[0] == 1
    D = XtX.design_matrix("y ~ 1", con, table="t")
    return D, np.array(a, dtype=float), np.array(b, dtype=float)


def _close(got, want):
    """Equal up to rounding, NaN and infinities in the same places."""
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=1e-12, atol=0)


def _vals(col):
    """The values of a column in the order of `id`."""
    return col.to_frame(keep="id").sort_values("id").iloc[:, 1].to_numpy()


def test_comparisons_follow_numpy(odd):
    D, a, b = odd
    A, B = D.column("a"), D.column("b")
    with np.errstate(invalid="ignore"):
        for op in ("<", "<=", ">", ">=", "==", "!="):
            for x, y, xv, yv in ((A, B, a, b), (A, 2.0, a, 2.0), (2.0, B, 2.0, b), (A, NAN, a, NAN), (A, INF, a, INF),
                                 (np.float64(-INF), B, -INF, b), (A, A, a, a)):
                got = eval(f"x {op} y")
                assert isinstance(got, RemoteColumn) and got._lgl
                want = eval(f"xv {op} yv")
                v = _vals(got)
                assert v.dtype == bool
                assert np.array_equal(v, want), (op, x, y)
    # numpy's ufuncs dispatch too
    assert np.array_equal(_vals(np.less(A, B)), a < b)
    assert np.array_equal(_vals(np.not_equal(A, B)), a != b)
    assert np.asarray(A < B).dtype == bool


def test_boolean_columns(odd):
    D, a, b = odd
    A, B = D.column("a"), D.column("b")
    with np.errstate(invalid="ignore"):
        assert np.array_equal(_vals((A > 0) & (B < 3)), (a > 0) & (b < 3))
        assert np.array_equal(_vals((A > 0) | ~(B < 3)), (a > 0) | ~(b < 3))
        assert np.array_equal(_vals(np.logical_and(A > 0, True)), a > 0)
        assert np.array_equal(_vals(np.logical_not(A > 0)), ~(a > 0))
        assert np.array_equal(_vals(False | (A > 0)), a > 0)
        # NULL reads as NaN: np.isnan is True for both
        assert np.array_equal(_vals(np.isnan(A)), np.isnan(a))
        assert np.array_equal(_vals(np.isinf(B)), np.isinf(b))
        assert np.array_equal(_vals(np.isfinite(A)), np.isfinite(a))
        # 0 and 1 in arithmetic, never missing
        _close(_vals(1 + 2 * (A > 0)), 1 + 2 * (a > 0).astype(float))
        _close(_vals((A > 0) + (B > 0)), (a > 0).astype(float) + (b > 0))
        assert not np.isnan(_vals(A == B)).any()
    with pytest.raises(TypeError, match="Boolean"):
        A & (B > 0)
    with pytest.raises(TypeError, match="Boolean"):
        ~A
    with pytest.raises(TypeError, match="Boolean"):
        (A > 0) | 1
    with pytest.raises(TypeError, match="truth value"):
        bool(A > 0)
    with pytest.raises(TypeError, match="truth value"):
        if A == B:
            pass
    with pytest.raises(TypeError):
        A < np.zeros(D.n)


def test_columns_stay_hashable(odd):
    D, a, b = odd
    A = D.column("a")
    assert A in {A} and A in [A] and {A: 1}[A] == 1


def test_comparisons_of_products(con):
    d = _frame()
    d["id"] = np.arange(len(d))
    df = _load(con, d)
    D = XtX.design_matrix("y ~ f * x", con, table="d")
    E = XtX.design_matrix("y ~ f * x", df)
    b1 = np.linspace(-1, 1, D.p)
    b2 = b1[::-1]
    c = (D @ b1 > D @ b2) & (D.column("x") >= 0)
    got = c.to_frame(keep="id").set_index("id").loc[df.loc[E.index, "id"]].iloc[:, 0].to_numpy()
    assert np.array_equal(got, (E @ b1 > E @ b2) & (df.loc[E.index, "x"].to_numpy() >= 0))
    # a Boolean column as weights: the rows where it holds
    w = D.column("x") > 0
    keep = df.loc[E.index, "x"].to_numpy() > 0
    _same(D.crossprod(weights=w), E.crossprod(weights=keep.astype(float)))
    # matrix columns compare column by column
    M = D @ np.column_stack([b1, b2])
    assert np.array_equal(np.sort(np.asarray(M > 0).sum(axis=0)), np.sort(((E @ np.column_stack([b1, b2])) > 0).sum(axis=0)))
    D2 = XtX.design_matrix("y ~ f * x", con, table="d")
    with pytest.raises(ValueError, match="different remote designs"):
        D @ b1 > D2 @ b1
    with pytest.raises(ValueError, match="different remote designs"):
        np.maximum(D @ b1, D2 @ b1)


def test_comparisons_are_lazy(odd):
    D, a, b = odd
    n = len(D._log)
    c = ((D.column("a") > 0) | np.isnan(D.column("b"))) * D.column("a")
    assert len(D._log) == n
    c.to_numpy()
    assert len(D._log) == n + 1


def test_maximum_minimum(odd):
    D, a, b = odd
    A, B = D.column("a"), D.column("b")
    with np.errstate(invalid="ignore"):
        for f in (np.maximum, np.minimum):
            _close(_vals(f(A, B)), f(a, b))
            _close(_vals(f(A, 1.0)), f(a, 1.0))
            _close(_vals(f(-1.0, B)), f(-1.0, b))
            _close(_vals(f(A, NAN)), f(a, NAN))
            _close(_vals(f(A > 0, B)), f(a > 0, b))


def test_where(odd):
    D, a, b = odd
    A, B = D.column("a"), D.column("b")
    n = len(D._log)
    with np.errstate(invalid="ignore"):
        cases = [
            (XtX.where(A > B, A, B), np.where(a > b, a, b)),
            (XtX.where(A > 0, A, 0.0), np.where(a > 0, a, 0.0)),
            (XtX.where(np.isnan(A), -1.0, A), np.where(np.isnan(a), -1.0, a)),
            (XtX.where((A > 0) & (B > 0), 1.0, B), np.where((a > 0) & (b > 0), 1.0, b)),
            (XtX.where(A != A, 1.0, 2.0), np.where(a != a, 1.0, 2.0)),
        ]
        assert len(D._log) == n  # lazy
        for got, want in cases:
            _close(_vals(got), want)
        w = XtX.where(A > 0, B > 0, False)
        assert w._lgl and np.array_equal(_vals(w), np.where(a > 0, b > 0, False))
    with pytest.raises(TypeError, match="Boolean"):
        XtX.where(A, 1.0, 0.0)
    with pytest.raises(TypeError, match="Boolean"):
        XtX.where(np.ones(D.n, dtype=bool), A, 0.0)
    with pytest.raises(TypeError):
        XtX.where(A > 0, np.zeros(D.n), A)
    D2 = XtX.design_matrix("y ~ 1", D._con, table="t")
    with pytest.raises(ValueError, match="different remote designs"):
        XtX.where(A > 0, D2.column("a"), 0.0)
    assert XtX.where([True, False], [1, 2], [3, 4]).tolist() == [1, 4]


def _np_summary(f, v, axis=None):
    with np.errstate(invalid="ignore", over="ignore"):
        return getattr(np, f)(v, axis=axis)


@pytest.mark.parametrize("f", ["sum", "mean", "min", "max"])
def test_summaries_follow_numpy(odd, f):
    D, a, b = odd
    A, B = D.column("a"), D.column("b")
    fin = XtX.where(np.isfinite(A), A, 0.0)  # (finite, never missing)
    finv = np.where(np.isfinite(a), a, 0.0)
    with np.errstate(invalid="ignore"):
        cases = [
            (A, a),  # NULL and NaN: NaN
            (fin, finv),
            (fin * 3 - 1, finv * 3 - 1),
            (XtX.where(np.isnan(B), 1.0, B), np.where(np.isnan(b), 1.0, b)),  # inf and -inf: NaN for sum, mean
            (XtX.where(np.isnan(A), 1.0, A), np.where(np.isnan(a), 1.0, a)),  # +inf and -inf
            (XtX.where(np.isnan(A) | np.isinf(A), 1.0, A) + np.float64(1e308), np.where(np.isfinite(a), a, 1.0) + 1e308),
        ]
    for col, v in cases:
        n = len(D._log)
        got = getattr(col, f)()
        assert len(D._log) == n + 1  # one query
        want = _np_summary(f, v)
        np.testing.assert_allclose(float(got), want, rtol=1e-12)
        np.testing.assert_allclose(float(getattr(np, f)(col)), want, rtol=1e-12)  # numpy calls the method
        np.testing.assert_allclose(float(getattr(col, f)(axis=0)), want, rtol=1e-12)


def test_summaries_of_booleans_and_matrix_columns(con):
    d = _frame()
    d["id"] = np.arange(len(d))
    df = _load(con, d)
    D = XtX.design_matrix("y ~ f * x", con, table="d")
    E = XtX.design_matrix("y ~ f * x", df)
    rng = np.random.default_rng(9)
    b1, b2 = rng.normal(size=D.p), rng.normal(size=D.p)
    # same-design expressions assembled from separate products
    r = D.column("y") - (D @ b1 + D @ b2) / 2
    rv = df.loc[E.index, "y"].to_numpy() - (E @ b1 + E @ b2) / 2
    for f in ("sum", "mean", "min", "max"):
        np.testing.assert_allclose(getattr(r, f)(), getattr(rv, f)(), rtol=1e-10)
    pos = r > 0
    s = pos.sum()
    assert isinstance(s, (int, np.integer)) and s == (rv > 0).sum()
    np.testing.assert_allclose(pos.mean(), (rv > 0).mean())
    assert pos.min() == (rv > 0).min() and pos.max() == (rv > 0).max() and isinstance(pos.max(), np.bool_)
    # a matrix column: all values, per column (one query each), per row (a lazy column)
    B = np.column_stack([b1, b2, b1 - b2])
    M, Mv = D @ B, E @ B
    for f in ("sum", "mean", "min", "max"):
        np.testing.assert_allclose(getattr(M, f)(), getattr(Mv, f)(), rtol=1e-10)
        n = len(D._log)
        got = getattr(M, f)(axis=0)
        assert len(D._log) == n + 1
        assert got.shape == (3,)
        np.testing.assert_allclose(got, getattr(Mv, f)(axis=0), rtol=1e-10)
        row = getattr(M, f)(axis=1)
        assert isinstance(row, RemoteColumn) and len(D._log) == n + 1
        got = row.to_frame(keep="id").set_index("id").loc[df.loc[E.index, "id"]].iloc[:, 0].to_numpy()
        np.testing.assert_allclose(got, getattr(Mv, f)(axis=1), rtol=1e-10)
        np.testing.assert_allclose(getattr(np, f)(M, axis=0), getattr(Mv, f)(axis=0), rtol=1e-10)
    np.testing.assert_allclose(M.sum(axis=-1).to_numpy().sum(), Mv.sum())
    with pytest.raises(ValueError, match="axis"):
        r.sum(axis=1)
    with pytest.raises(ValueError, match="axis"):
        M.sum(axis=2)
    with pytest.raises(TypeError, match="only `axis`"):
        r.sum(dtype=np.float32)
    with pytest.raises(TypeError):
        np.sum(r, keepdims=True)
    D2 = XtX.design_matrix("y ~ f * x", con, table="d")
    with pytest.raises(ValueError, match="different remote designs"):
        (r - D2 @ b1).sum()


def test_summary_reads_no_rows(con):
    """A summary sends one aggregate: the statement returns one row, not the values."""
    d = _frame(n=2000)
    _load(con, d)
    D = XtX.design_matrix("y ~ f + x", con, table="d")
    r = (D.column("y") - D @ np.ones(D.p)) ** 2
    r.sum()
    sql = D._log[-1]
    assert sql.startswith("SELECT COUNT(*) AS n") and "SUM(" in sql
    assert len(con.execute(sql).fetchall()) == 1


def test_rowwise_min_max_sql_is_linear(con):
    """Roborev 1318: the row-wise min and max of a matrix column name each column a fixed number of times."""
    d = _frame()
    _load(con, d)
    D = XtX.design_matrix("y ~ x", con, table="d")
    lens = {}
    for k in (10, 40):
        B = np.vstack([np.linspace(-1, 1, k), np.linspace(1, 2, k)])
        M = D @ B
        for f in ("min", "max"):
            row = getattr(M, f)(axis=1)
            lens[(k, f)] = len(row.sql)
            np.testing.assert_allclose(np.sort(row.to_numpy()), np.sort(getattr(np.asarray(M), f)(axis=1)))
    for f in ("min", "max"):
        assert lens[(40, f)] < 5 * lens[(10, f)]
    # a missing value in a row gives NaN there
    A, Bc = D.column("CASE WHEN x > 0 THEN NULL ELSE x END"), D.column("x")
    from XtX._remote_columns import RemoteColumn as RC
    two = RC._raw(D, A._sql + Bc._sql, (), False)
    x = np.asarray(Bc)
    got = np.sort(two.max(axis=1).to_numpy())
    want = np.sort(np.where(x > 0, np.nan, x))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))


def test_maximum_of_booleans_is_boolean(odd):
    D, a, b = odd
    A, B = D.column("a"), D.column("b")
    with np.errstate(invalid="ignore"):
        for got, want in ((np.maximum(A > 0, B > 0), np.maximum(a > 0, b > 0)),
                          (np.minimum(A > 0, True), np.minimum(a > 0, True)),
                          (np.maximum(False, B > 0), np.maximum(False, b > 0))):
            assert got._lgl and np.array_equal(_vals(got), want)
        assert not np.maximum(A > 0, B)._lgl
    M = RemoteColumn._raw(D, (A > 0)._sql + (B > 0)._sql, (), False, lgl=True)
    assert M.max(axis=1)._lgl
