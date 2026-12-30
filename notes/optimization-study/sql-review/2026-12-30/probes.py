"""Print discrepancies independently. All tables live in private in-memory databases."""

import sqlite3
from contextlib import closing
from unittest.mock import patch

import duckdb
import numpy as np
from formulaic import model_matrix

import XtX
from XtX import _core, _fuse


def design(con, formula, table):
    return model_matrix(formula, con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": table})


def check(label, run, expected):
    try:
        got = np.asarray(run())
        if got.dtype.kind in "iuf":
            ok = got.shape == np.shape(expected) and np.allclose(got, expected, rtol=1e-12, atol=0, equal_nan=True)
        else:
            ok = np.array_equal(got, expected)
        got = got.tolist()
    except Exception as error:
        got, ok = str(error).splitlines()[0][:140], False
    print("PASS" if ok else "DIFF", label, "observed", got, "expected", expected)


def fusion(con):
    con.execute("CREATE TABLE missing(k VARCHAR, x INTEGER)")
    con.execute("INSERT INTO missing VALUES (NULL, 1)")
    x = design(con, "~ k", "missing").column("x")
    expected = [x.sum(), (x * x).sum()]
    flush = _fuse._flush

    def bounded_flush():
        # Turn the first iteration with no possible progress into a diagnostic.
        if not _fuse._state.pending and not _fuse._state.todo:
            raise RuntimeError("waiting for an unfinished query with both queues empty")
        return flush()

    def fused():
        return list(XtX.design_fuse(a=lambda: x.sum(), b=lambda: (x * x).sum()).values())

    with patch.object(_fuse, "_flush", bounded_flush):
        check("fused reductions on empty input", fused, expected)

    con.execute("CREATE TABLE nums AS SELECT i AS x FROM range(1,4) t(i)")
    d = design(con, "~ x", "nums")
    for fn in ["nextval", '"nextval"']:
        con.execute("CREATE OR REPLACE SEQUENCE seq START 1")

        def product():
            return d.T @ f"{fn}('seq')"

        # The intercept alone is independent of which row gets which sequence value.
        check(fn, lambda: [a[0] for a in XtX.design_fuse(a=product, b=product).values()], [6, 15])


def values(con):
    con.execute("CREATE TABLE obs(k HUGEINT, x DOUBLE, w DOUBLE)")
    con.execute("INSERT INTO obs VALUES (9007199254740992,1,2), (9007199254740993,2,3)")
    d = design(con, "~ 0 + x", "obs")
    for key in ("k", "s.k", "(k)"):
        check(f"group sums by {key}", lambda: XtX.design_statistic(d, "sum", by=key).values, [[1], [2]])
        check(f"group means by {key}",
              lambda: XtX.design_statistic(d, "mean", by=key, weights="w").values, [[1], [2]])
    check("distinct retained IDs", lambda: d.column("x").to_frame(keep="k").k.nunique(), 2)
    con.execute("CREATE TABLE single AS SELECT 2.0 AS x")
    con.execute("CREATE SEQUENCE w START 1")
    d = design(con, "~ x", "single")
    before = len(d._log)
    check("weighted mean", lambda: d.mean(weights="nextval('w')"), [1, 2])
    print("Weighted mean queries", len(d._log) - before)
    con.execute("CREATE TABLE scaled AS SELECT 1e-200 AS x, 1e200 AS s, 1e200 AS w")
    d = design(con, "~ 0 + x", "scaled")
    s = d.column("s") * d
    check("scaled sum", lambda: s.sum(weights="w"), [1e200])
    check("scaled mean", lambda: s.mean(weights="w"), [1])


def sqlite(con):
    con.execute("CREATE TABLE obs(x REAL, w REAL, u REAL AS (x+1) VIRTUAL, v REAL AS (x*x) STORED)")
    con.execute("INSERT INTO obs(x) VALUES (4),(2),(1),(9)")
    d = design(con, "~ 1", "obs")
    x = d.column("x")[:, None]
    for op in (x.max, x.min):
        check(op.__name__, lambda: np.sort(op(axis=1).to_numpy()), [1, 2, 4, 9])
    check("all weights NULL", lambda: d.mean(weights="w"), [np.nan])
    con.execute("CREATE TABLE derived(x REAL, u REAL AS (x+1) VIRTUAL, v REAL AS (x*x) STORED)")
    con.execute("INSERT INTO derived(x) VALUES (1),(2),(3)")
    check("generated columns", lambda: design(con, "~ .", "derived").columns, ["Intercept", "x", "u", "v"])
    cols = [f"f{i}" for i in range(14)]
    con.execute("CREATE TABLE factors(" + ", ".join(f"{f} VARCHAR" for f in cols) + ")")
    con.executemany("INSERT INTO factors VALUES (" + ",".join("?" * len(cols)) + ")", [[v] * len(cols) for v in "ab"])
    d = design(con, "~ (" + "+".join(cols) + ")**2", "factors")
    check("pairwise interactions, intercept count", lambda: d.crossprod()[0, 0], 2)


def size(con):
    # Count SQL bytes without executing the large expressions or fetching a wide result.
    d = design(con, "~ 1", "obs")
    z, expr = d.column("x"), "x"
    for _ in range(7):
        z, expr = np.log(1 + z), f"log(1 + {expr})"
    print("log bytes, ufunc and expression", len(z._sql[0]), len(d.column(expr)._sql[0]))
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE t(x REAL)")
        d = design(db, "~ 1", "t")
        text = d.column("1/(" * 9 + "x" + ")" * 9)._sql[0]
        print("Division bytes, before and after SQLite translation", len(text), len(d._con.translate(text)))

    names = [f"x{i}" for i in range(128)]
    cols = ", ".join(f"i AS {col}" for col in names)
    con.execute(f"CREATE TABLE wide AS SELECT i::VARCHAR AS f, {cols} FROM range(4000) t(i)")
    d = design(con, "~ f + " + " + ".join(names), "wide")
    req = ([], None, None, True, False, True, None)
    sql = _core.sql_request(d._desc, "moments", req, "duckdb", False)[1]
    levels = [len(v.levels) for v in d._vars]
    shared, parts = _core.sql_fuse(sql, [levels] * len(sql), "duckdb")

    def count(q):
        rows = 4000 if "GROUP BY" in q else 1
        return rows * (q.count(" AS __xtx_m") + q.count(" AS __xtx_a"))

    after = [q for q in shared if q] + [q for q, part in zip(sql, parts) if part is None]
    print("Aggregate values, before and after fusion", sum(map(count, sql)), sum(map(count, after)))


if __name__ == "__main__":
    print("XtX", XtX.__version__, "DuckDB", duckdb.__version__, "SQLite", sqlite3.sqlite_version)
    with duckdb.connect(config={"threads": 1}) as con:
        fusion(con)
        values(con)
        size(con)
    with closing(sqlite3.connect(":memory:")) as db:
        sqlite(db)
