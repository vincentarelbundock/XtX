"""D.column(expr): R's with(D, expr) for designs in memory (numpy) and remote (lazy SQL)."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb

import XtX
from test_remote import _frame, _load, _same


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _na_frame():
    d = _frame(n=60, na=True)
    d.index = np.arange(1000, 1060)
    return d


def test_memory_lines_up_with_matrix_rows():
    d = _na_frame()
    D = design_matrix("y ~ x + f", d)
    assert D.n < len(d)  # (rows with a missing x or f were dropped)
    ok = d[["x", "f"]].notna().all(axis=1).to_numpy()
    y = D.column("y")
    assert y.dtype == np.float64 and y.shape == (D.n,)
    assert np.array_equal(y, d["y"].to_numpy()[ok])
    b = np.linalg.lstsq(np.asarray(D), y, rcond=None)[0]
    resid = y - D @ b
    assert resid.shape == (D.n,)
    assert np.allclose(np.asarray(D).T @ resid, 0, atol=1e-9)
    z = D.column("np.log(z) * y + x ** 2")
    zz = d[ok]
    assert np.array_equal(z, np.log(zz.z) * zz.y + zz.x ** 2)


def test_rows_selection_scale_and_new_data():
    d = _na_frame()
    D = design_matrix("y ~ x + f", d)
    y, x = D.column("y"), D.column("x")
    i = np.array([5, 0, 5, 7])
    # (an aggregate is over the selected rows, as R's with(D[i, ], expr))
    assert np.allclose(D[i].column("y - x.mean()"), y[i] - x[i].mean(), rtol=1e-15)
    assert np.array_equal(D[2:9][np.array([True] + [False] * 6)].column("y - x.mean()"), [0.0 + y[2] - x[2]])
    assert np.array_equal(D[::-1][3:].column("y"), D.column("y")[::-1][3:])
    S = 3.0 * D[i]  # a scale is ignored
    assert np.array_equal(S.column("y"), D.column("y")[i])
    d2 = d.iloc[10:40].copy()
    E = design_matrix(D, d2)
    ok = d2[["x", "f"]].notna().all(axis=1).to_numpy()
    assert np.array_equal(E.column("y"), d2["y"].to_numpy()[ok])
    assert np.array_equal(E[[0, 1]].column("x"), d2["x"].to_numpy()[ok][:2])


def test_polars_and_context():
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")  # (Polars needs it for the text columns)
    d = _na_frame().reset_index(drop=True)
    dp = pl.from_pandas(d)
    D = design_matrix("y ~ x + z", dp)
    E = design_matrix("y ~ x + z", d)
    assert D.n == E.n
    assert np.array_equal(D.column("y * z"), E.column("y * z"))
    F = design_matrix("y ~ x + z", d, context={"scale": 10.0, "shift": np.float64(2)})
    ok = d["x"].notna().to_numpy()
    assert np.array_equal(F.column("scale * y + shift"), 10.0 * d.y.to_numpy()[ok] + 2)
    with_ctx = design_matrix(F, d, context={"scale": 3.0})
    assert np.array_equal(with_ctx.column("scale * y"), 3.0 * d.y.to_numpy()[ok])


def test_nullable_dtype_and_boolean():
    d = pd.DataFrame({"y": pd.array([1, 2, None, 4, 5, 6], dtype="Int64"), "x": [1.0, 2, 3, 4, 5, 7],
                      "b": [True, False, True, True, False, True]})
    D = design_matrix("x ~ b", d)
    assert np.array_equal(D.column("y"), [1, 2, np.nan, 4, 5, 6], equal_nan=True)
    assert np.array_equal(D.column("b"), [1, 0, 1, 1, 0, 1])
    assert np.array_equal(D.column("(x > 3) & b"), [0, 0, 0, 1, 0, 1])


def test_dense_fallback():
    d = _na_frame()
    D = design_matrix("y ~ 2:x + f", d)  # a scaled term: formulaic's dense matrix
    assert D._structure is None
    ok = d[["x", "f"]].notna().all(axis=1).to_numpy()
    assert D.n == ok.sum()
    assert np.array_equal(D.column("y"), d["y"].to_numpy()[ok])
    assert np.array_equal(D[[3, 1]].column("x"), d["x"].to_numpy()[ok][[3, 1]])


def test_errors():
    d = _na_frame()
    D = design_matrix("y ~ x", d)
    M = XtX.from_array(np.ones((4, 2)))
    with pytest.raises(ValueError, match="This design has no data \\(built from a matrix\\): use the vectors themselves."):
        M.column("y")
    with pytest.raises(TypeError, match="not numeric"):
        D.column("f")
    with pytest.raises(TypeError, match="not numeric"):
        D.column("f.astype(str)")
    with pytest.raises(ValueError, match="one value per row"):
        D.column("1.0")  # (a scalar is not broadcast)
    with pytest.raises(ValueError, match="one value per row"):
        D.column("np.c_[y, y]")
    with pytest.raises(ValueError, match="nope"):
        D.column("nope + 1")
    with pytest.raises(TypeError):
        D.column(3)


def test_remote_translated_equals_memory(con):
    d = _frame(n=300, na=True)
    d["id"] = np.arange(len(d))
    df = _load(con, d)
    D = design_matrix("y ~ x + f", con, table="d")
    E = design_matrix("y ~ x + f", df)
    idx = df.loc[E.index, "id"].to_numpy()
    exprs = ["y + 2 * x", "np.log(z) - y", "log(z) + exp(y) / 3", "np.sqrt(z) * abs(x) ** 2", "I(y ** 2) - 1",
             "-x + y2 / z", "y"]
    for e in exprs:
        col = D.column(e)
        assert isinstance(col, XtX._remote_columns.RemoteColumn)
        assert "ln(" in col.sql or "log" not in e
        out = col.to_frame(keep="id").set_index("id").loc[idx].iloc[:, 0].to_numpy()
        _same(out, E.column(e))
    # combines with D @ b
    b = np.random.default_rng(1).normal(size=D.p)
    r = (D.column("y + x") - D @ b).to_frame(keep="id").set_index("id").loc[idx].iloc[:, 0].to_numpy()
    _same(r, E.column("y + x") - E @ b)


def test_remote_log_is_natural_and_sql_fallback(con):
    d = pd.DataFrame({"y": [1.0, 2.0, 4.0, 8.0], "x": [1.0, 10.0, 100.0, 0.0], "f": list("abab")})
    _load(con, d)
    D = design_matrix("y ~ x + f", con, table="d")
    got = np.sort(np.asarray(D.column("log(y)")))
    assert np.allclose(got, np.sort(np.log(d.y)))
    z = np.asarray(D.column("log(x)"))  # R's log at zero: -Inf
    assert np.sort(z)[0] == -np.inf
    # text DuckDB computes, not a Python expression: SQL, where log() is base 10
    sql = np.sort(np.asarray(D.column("CASE WHEN y > 2 THEN log(x + 1) ELSE 0 END")))
    assert np.allclose(sql, np.sort([0.0, 0.0, np.log10(101), np.log10(1)]))
    assert sorted(np.asarray(D.column("x"))) == sorted(d.x)
    with pytest.raises(ValueError, match="not numeric"):
        D.column("f")


def test_dense_fallback_polars():
    # (formulaic's dense matrix for a term the structure does not describe, on polars data)
    pl = pytest.importorskip("polars")
    pdf = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0], "x": [1.0, 2.0, np.nan, 4.0, 6.0]})
    d = pl.from_pandas(pdf)
    D = design_matrix("y ~ 2:x", d)
    ref = design_matrix("y ~ 2:x", pdf)
    assert not D.structured
    assert np.array_equal(np.asarray(D), np.asarray(ref))
    assert D.columns == ref.columns
    assert np.array_equal(D.column("y - x"), ref.column("y - x"))


def test_remote_sql_text_column_is_double():
    # (xtx#yfee) SQL text that is BOOLEAN (a comparison) is cast to DOUBLE: 0 or 1 in arithmetic
    c = duckdb.connect()
    d = pd.DataFrame({"x": [-1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
    c.register("d", d)
    D = design_matrix("y ~ x", c, table="d")
    p = D.column("x > 0 AND y < 3")
    assert np.array_equal(np.sort(np.asarray(p * 2 + 1)), [1.0, 1.0, 3.0])
    assert np.allclose(np.sort(np.asarray(D.column("x") * D.column("x > 0"))), [0.0, 2.0, 3.0])
    assert float(p.sum()) == 1.0
    c.close()


def test_remote_sql_text_column_keeps_its_type_as_a_key():
    # (Roborev 1320) SQL text is DOUBLE in arithmetic, but as `by` it keeps its own type: strings, exact integers
    c = duckdb.connect()
    c.execute("CREATE TABLE d (x DOUBLE, y DOUBLE, k BIGINT)")
    c.execute("INSERT INTO d VALUES (-1, 1, 1000000000000000001), (2, 2, 1000000000000000001), "
              "(3, 3, 1000000000000000003), (4, 4, 7)")
    D = design_matrix("y ~ x", c, table="d")
    s = XtX.design_statistic(D, "sum", by=D.column("CASE WHEN x > 0 THEN 'pos' ELSE 'neg' END"))
    assert list(s.index) == ["neg", "pos"] and np.array_equal(s.to_numpy(), [[1.0, -1.0], [3.0, 9.0]])
    s = XtX.design_statistic(D, "sum", by=D.column("CASE WHEN x > -5 THEN k ELSE 0 END"))
    assert list(s.index) == [7, 10**18 + 1, 10**18 + 3]
    assert np.array_equal(s["Intercept"], [1.0, 2.0, 1.0])
    assert np.allclose(np.sort(np.asarray(D.column("CASE WHEN x > -5 THEN k ELSE 0 END") * 1)),
                       np.sort([1e18 + 1, 1e18 + 1, 1e18 + 3, 7.0]))
    c.close()


def test_later_changes_of_the_data_do_not_reach_the_design():
    d = pd.DataFrame({"x": [1.0, 2.0, 4.0], "y": [2.0, 4.0, 8.0]})
    D = design_matrix("~ x", d)
    d["x"] = d.x - d.x.mean()
    d.sort_index(ascending=False, inplace=True)
    np.testing.assert_array_equal(D.column("x"), np.asarray(D)[:, 1])
    np.testing.assert_allclose(XtX.qr(D).coef(D.column("y")), [0, 2], atol=1e-14)
