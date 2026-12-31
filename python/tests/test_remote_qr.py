"""qr() of remote designs: against exact solutions shared with R (r/inst/golden/qr_remote.csv), against qr() of the
same rows in memory, and the hard cases of r/inst/tinytest/test_qr.R and test_qr_center.R."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX

duckdb = pytest.importorskip("duckdb")
GOLDEN = Path(__file__).resolve().parents[2] / "r" / "inst" / "golden"


@pytest.fixture
def con():
    c = duckdb.connect(config={"threads": 1})
    yield c
    c.close()


def _data(n=300):
    r = np.random.default_rng(1)
    d = pd.DataFrame({"id": np.arange(n), "y": r.normal(size=n), "y2": r.normal(size=n) + 5, "x": r.normal(size=n) + 50,
                      "z": r.normal(size=n), "w": r.uniform(0.5, 2, n), "f": r.choice(list("abc"), n)})
    return d.assign(far=d.z + 1e6, year=1990.0 + r.integers(0, 30, n), zero=0.0, twice=2 * d.x)


def _pair(con, formula, d):
    con.execute("CREATE OR REPLACE TABLE d AS SELECT * FROM d")
    return design_matrix(formula, con, table="d"), design_matrix(formula, d)


def _log(D):
    return getattr(D, "_base", D)._log


def _count(D, f):
    D.columns  # (the levels of the factors are read once)
    n = len(_log(D))
    return f(), len(_log(D)) - n


def _numbers(s):
    return [float(v.replace("NA", "nan")) for v in s.split()]


def _by_id(col):
    return col.to_frame(keep="id").set_index("id").sort_index().to_numpy()


@pytest.mark.skipif(not (GOLDEN / "qr_remote.csv").is_file(), reason="standalone checkout")
def test_golden(con):
    con.read_csv(str(GOLDEN / "qr_remote_data.csv")).create("d")
    cases = pd.read_csv(GOLDEN / "qr_remote.csv", dtype=str, keep_default_na=False)
    for k in cases.to_dict("records"):
        D = design_matrix(k["formula"].replace("^", "**"), con, table="d")
        if k["filter"]:
            D = D.filter(D.column("z") > 0)
        y = {v: D.column(v) for v in ("y", "y2")}
        if k["scale"]:
            w = D.column(k["scale"])
            D, y = w * D, {v: w * e for v, e in y.items()}
        q, sent = _count(D, lambda: XtX.qr(D))
        assert (q.rank, " ".join(str(j + 1) for j in q.pivot), sent) == (int(k["rank"]), k["pivot"], int(k["qr"])), k
        for v, e in y.items():
            b, sent = _count(D, lambda: q.coef(e))
            np.testing.assert_allclose(b, _numbers(k[v]), rtol=1e-7, atol=0, err_msg=k["name"])
            assert sent == 1 if k["coef"] == "1" else 2 <= sent <= 4, k
        # with the response, X'y comes from the scan of X'X
        q = XtX.qr(D, y=y["y"])
        b, sent = _count(D, lambda: q.coef(y["y"]))
        assert sent == 0 if k["coef"] == "1" else 1 <= sent <= 3, k
        np.testing.assert_allclose(b, _numbers(k["y"]), rtol=1e-7, atol=0, err_msg=k["name"])


@pytest.mark.parametrize("formula", ["~ x + z + f", "~ x * f", "~ 0 + f + z", "~ far + f", "~ year + I(year**2)",
                                     "~ x + twice + f", "~ zero + x", "~ 1"])
@pytest.mark.parametrize("scaled", [False, True])
def test_methods_match_memory(con, formula, scaled):
    d = _data()
    D, E = _pair(con, formula, d)
    Y = [D.column("y"), D.column("y2")]
    A = d[["y", "y2"]].to_numpy()
    if scaled:
        s = np.sqrt(D.column("w"))
        a = np.sqrt(d.w.to_numpy())
        D, Y, E, A = s * D, [s * v for v in Y], a * E, a[:, None] * A
    q, m = XtX.qr(D), XtX.qr(E)
    assert q.rank == m.rank
    np.testing.assert_array_equal(q.pivot, m.pivot)
    k = q.rank
    close = dict(rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(q.R(), m.R(), **close)
    # (the coefficients of far columns lose the digits of their condition number: compared on the unit of the fit)
    size = np.sqrt((np.asarray(E) ** 2).sum(axis=0))[:, None]
    np.testing.assert_allclose(size * q.coef(Y), size * m.coef(A), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(q.qty(Y), m.qty(A), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(_by_id(q.fitted(Y)), m.fitted(A), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(_by_id(q.resid(Y)), m.resid(A), rtol=1e-7, atol=1e-7)
    z = np.arange(1.0, k + 1)
    np.testing.assert_allclose(_by_id(q.qy(z))[:, 0], m.qy(z), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(_by_id(q.Q()), m.Q(), rtol=1e-6, atol=1e-6)


def test_rows_are_lazy_columns(con):
    D, _ = _pair(con, "~ x + f", _data())
    q = XtX.qr(D)
    one, sent = _count(D, lambda: q.fitted("y"))
    assert isinstance(one, XtX.RemoteColumn) and one.ndim == 1 and sent == 1  # (X'y: no rows are read)
    assert list(one.to_frame()) == [".fitted"]
    assert list(q.resid(["y", "y2"]).to_frame()) == [".resid1", ".resid2"]
    assert list(q.qy(np.ones(4)).to_frame()) == [".qy"]
    assert list(q.Q().to_frame()) == [".Q1", ".Q2", ".Q3", ".Q4"]
    # they compose with the design
    np.testing.assert_allclose(D.T @ q.resid("y"), 0, atol=1e-7)
    np.testing.assert_allclose(q.Q().T @ q.Q(), np.eye(4), atol=1e-9)


def test_responses(con):
    d = _data()
    D, _ = _pair(con, "~ x + f", d)
    q = XtX.qr(D)
    b = q.coef("y")
    assert b.shape == (4,) and q.coef(["y"]).shape == (4, 1)
    for y in (D.column("y"), "y + 0", '"y"'):
        np.testing.assert_allclose(q.coef(y), b, rtol=1e-12)
    np.testing.assert_allclose(q.coef("y > 0"), q.coef(D.column("y") > 0), rtol=1e-12)
    np.testing.assert_allclose(q.coef(["y", D.column("y2")]), np.column_stack([b, q.coef("y2")]), rtol=1e-12)
    np.testing.assert_allclose(q.coef(D @ np.arange(1.0, 5.0)), np.arange(1.0, 5.0), rtol=1e-9)
    with pytest.raises(TypeError, match="no order"):
        q.coef(d.y.to_numpy())
    with pytest.raises(ValueError, match="at least one"):
        q.coef([])
    other, _ = _pair(con, "~ x", d)
    with pytest.raises(ValueError, match="another remote design"):
        q.coef(other.column("y"))
    with pytest.raises(ValueError, match="another remote design"):
        XtX.qr(D, y=other.column("y"))


def test_known_response_is_only_that_response(con):
    # the X'y of qr(y=) answers for the same expression only
    d = _data()
    D, E = _pair(con, "~ x + f", d)
    q = XtX.qr(D, y=["y", "y2"])
    m = XtX.qr(E).coef(d[["y", "y2"]].to_numpy())
    b, sent = _count(D, lambda: q.coef(["y", "y2"]))
    assert sent == 0
    np.testing.assert_allclose(b, m, rtol=1e-8)
    b, sent = _count(D, lambda: q.coef(["y2", "y"]))
    assert sent == 1
    np.testing.assert_allclose(b, m[:, ::-1], rtol=1e-8)
    with pytest.raises(TypeError, match="remote"):
        XtX.qr(E, y=d.y)


def test_missing_response(con):
    d = _data()
    d.loc[3, "y"] = np.nan
    D, E = _pair(con, "~ z + f:year", d)  # (refined from the rows)
    q = XtX.qr(D)
    b = q.coef(["y", "y2"])
    assert np.isnan(b[:, 0]).all()
    np.testing.assert_allclose(b[:, 1], XtX.qr(E).coef(d.y2.to_numpy()), rtol=1e-8)
    with pytest.raises(ValueError, match="missing"):
        q.fitted("y")
    F = D.filter(np.isfinite(D.column("y")))
    np.testing.assert_allclose(XtX.qr(F).coef("y"), XtX.qr(E[d.y.notna().to_numpy()]).coef(d.y.dropna().to_numpy()),
                               rtol=1e-8)


def test_rank_zero_and_empty(con):
    d = _data()
    D, E = _pair(con, "~ x + f", d)
    q, m = XtX.qr(D.filter(D.column("x") < -1e9)), XtX.qr(E[:0])
    assert q.rank == m.rank == 0
    np.testing.assert_array_equal(q.pivot, m.pivot)
    assert np.isnan(q.coef("y")).all() and q.qty("y").shape == (0,)
    q = XtX.qr(design_matrix("~ 0 + zero", con, table="d"))
    assert q.rank == 0
    np.testing.assert_array_equal(np.asarray(q.fitted("y")), np.zeros(len(d)))
    with pytest.raises(ValueError, match="rank"):
        q.Q()


def test_values_out_of_range(con):
    d = _data()
    d["tiny"], d["big"], d["pos"] = d.z * 1e-200, d.z * 1e200, np.arange(len(d)) * 1.0
    con.execute("CREATE TABLE d AS SELECT * FROM d")
    for formula, match in [("~ tiny + x", "underflow"), ("~ big", "NA/NaN/Inf"), ("~ np.log(pos)", "NA/NaN/Inf")]:
        with pytest.raises(ValueError, match=match):
            XtX.qr(design_matrix(formula, con, table="d"))


def test_solve_and_tol(con):
    con.execute("CREATE TABLE s AS SELECT * FROM (VALUES (1.0, 1.0), (2.0, 3.0)) t(y, x)")
    q = XtX.qr(design_matrix("~ x", con, table="s"))
    np.testing.assert_allclose(q.solve("y"), [0.5, 0.5])
    D, E = _pair(con, "~ zero + x", _data())
    with pytest.raises(ValueError, match="singular"):
        XtX.qr(D).solve("y")
    with pytest.raises(ValueError, match="square"):
        XtX.qr(design_matrix("~ x", con, table="d")).solve()
    with pytest.raises(ValueError, match="tol"):
        XtX.qr(D, tol=-1)
    D, E = _pair(con, "~ x + z", _data())
    for tol in (0.0, 1e-7, 0.01, 0.5, 2.0):
        q, m = XtX.qr(D, tol), XtX.qr(E, tol)
        assert q.rank == m.rank
        np.testing.assert_array_equal(q.pivot, m.pivot)


def test_year_and_its_square(con):
    # X'X alone leaves 4 digits. The last coefficient does not depend on the origin of the year.
    n = 20000
    r = np.random.default_rng(3)
    year = r.integers(1990, 2020, n).astype(float)
    d = pd.DataFrame({"year": year, "y": 0.3 * year - 0.01 * (year - 2005) ** 2 + r.normal(size=n)})
    D, _ = _pair(con, "~ year + I(year**2)", d)
    c = year - 2005
    b = np.linalg.lstsq(np.column_stack([np.ones(n), c, c**2]), d.y.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(XtX.qr(D).coef("y")[2], b[2], rtol=1e-10)


def test_unrepresentative_sample(con):
    # the first rows, which choose the constants, are unlike the others: any constant gives the same results
    n = 5000
    r = np.random.default_rng(2)
    d = pd.DataFrame({"y": r.normal(size=n), "x": np.where(np.arange(n) < 2500, 1e4, 0) + r.normal(size=n),
                      "f": r.choice(list("ab"), n)})
    D, E = _pair(con, "~ x * f", d)
    q, m = XtX.qr(D), XtX.qr(E)
    assert q.rank == m.rank
    np.testing.assert_allclose(q.coef("y"), m.coef(d.y.to_numpy()), rtol=1e-7)


@pytest.mark.parametrize("formula", ["~ x + f", "~ x + twice", "~ far"])
def test_within_a_fused_block(con, formula):
    D, _ = _pair(con, formula, _data())
    b = XtX.qr(D).coef("y")
    with XtX.design_fuse() as out:
        out.output(b=XtX.qr(D).coef("y"), xtx=D.crossprod())
    np.testing.assert_allclose(out["b"], b, rtol=1e-10)


def test_combination_of_nearly_equal_columns_is_dropped(con):
    # as in memory (test_qr.py) and in R
    for k in (104729, 57, 31):
        m = np.cumsum((np.arange(1, 402) * k) % 101 - 50)
        d = pd.DataFrame({"price": (100 + m / 1e5)[1:], "lagged": (100 + m / 1e5)[:-1]})
        d["change"] = d.price - d.lagged
        con.execute("CREATE OR REPLACE TABLE dn AS SELECT * FROM d")
        for formula, p in (("~ price + lagged + change", 4), ("~ 0 + lagged + change + price", 3)):
            assert XtX.qr(design_matrix(formula, con, table="dn")).rank == p - 1, (k, formula)


@pytest.mark.parametrize("degree", [5, 6, 7])
def test_powers_of_a_variable(con, degree):
    # X'X has few digits left, or none (in memory, against exact arithmetic: test_qr.py)
    r = np.random.default_rng(1)
    d = pd.DataFrame({"x": r.uniform(3, 4, 200), "y": r.normal(size=200)})
    D, E = _pair(con, "~ x + " + " + ".join(f"I(x**{k})" for k in range(2, degree + 1)), d)
    p, q = XtX.qr(D), XtX.qr(E)
    assert p.pivot.tolist() == q.pivot.tolist() and p.rank == q.rank
    np.testing.assert_allclose(np.diag(p.R())[:p.rank], np.diag(q.R())[:p.rank], rtol=1e-6)
    e = d.y - np.asarray(E) @ np.nan_to_num(p.coef("y"))
    np.testing.assert_allclose(e @ e, np.sum(q.resid(d.y)**2), rtol=1e-8)


@pytest.mark.parametrize("offset", [1e4, 1e8, 1.7e9])
@pytest.mark.parametrize("formula", ["age + age:ts", "ts + age:ts", "f/age/ts", "0 + age + age:ts",
                                     "f * ts", "ts + I(ts**2)", "age + twice + age:ts",
                                     "off + off:ts", "f/off/ts"])
def test_remote_shift(con, formula, offset):
    d = _data(1000)
    d["age"] = d.x
    d["off"] = 1e8 + d.z ** 2
    d["ts"] = offset * (1 + 0.01 * d.z)
    D, E = _pair(con, "~ " + formula, d)
    X = np.asarray(E)
    # twice duplicates age, and off is constant to the rank tolerance
    # within each level. Compare the independent columns to LAPACK.
    keep = [i for i, name in enumerate(E.columns) if name != "twice" and not ("off" in name and "ts" not in name)]
    for w in (None, D.column("w")):
        a = np.ones(len(d)) if w is None else d.w.to_numpy()
        y = D.column("y")
        q = XtX.qr(D if w is None else w * D)
        b = q.coef(y if w is None else w * y)
        assert q.rank == len(keep)
        np.testing.assert_array_equal(q.pivot[:q.rank], keep)
        M, v = a[:, None] * X[:, keep], a * d.y.to_numpy()
        Q, R = np.linalg.qr(M)
        ref = np.linalg.solve(R, Q.T @ v)
        np.testing.assert_allclose(b[keep], ref, rtol=1e-6, atol=1e-16)
        np.testing.assert_allclose(v - M @ b[keep], v - Q @ (Q.T @ v), atol=1e-7)
        np.testing.assert_allclose(np.sum(_by_id(q.Q()) ** 2, axis=1), np.sum(Q ** 2, axis=1), atol=1e-7)
