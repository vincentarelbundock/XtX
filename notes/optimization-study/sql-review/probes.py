"""Print observed and expected results for isolated SQL generation cases."""
import sqlite3
from contextlib import closing

import duckdb
import numpy as np
from formulaic import model_matrix

import XtX
from XtX import _core


def design(con, formula, table="d", compress="never"):
    params = {"table": table, "compress": compress} if table else {}
    return model_matrix(formula, con, materializer=XtX.FormulaicMaterializer, materializer_params=params)


def check(label, run, want):
    try:
        got = np.asarray(run())
        ok = np.array_equal(got, want)
        got = got.tolist()
    except Exception as error:
        ok, got = False, str(error).splitlines()[0][:140]
    print("PASS" if ok else "DIFF", label, "observed", got, "expected", want)


def products(con):
    for exponent in (600, -600):
        con.execute(f"CREATE OR REPLACE TABLE d AS SELECT pow(2,{exponent}) AS x, "
                    f"pow(2,{-exponent}) AS z, 1 AS w")
        d = design(con, "~ 0 + x:z")
        check(f"interaction 2^{exponent}", lambda: d.crossprod(), [[1]])
        check("unit weights", lambda: d.crossprod(weights="w"), [[1]])
    con.execute("CREATE OR REPLACE TABLE d AS SELECT 1e200 AS x, 1e-200 AS z, 1e-200 AS w FROM range(2)")
    for mode in ("never", "always"):
        d = design(con, "~ 0 + x + z", compress=mode)
        check(f"weighted off-diagonal, compression {mode}", lambda: d.crossprod(weights="w")[0, 1], 2e-200)
    con.execute("CREATE OR REPLACE TABLE d AS SELECT * FROM (VALUES (1), (2), (NULL)) t(x)")
    check("zero exponent", lambda: design(con, "~ I(x**0)").shape[0], 3)
    con.execute("CREATE TYPE lev AS ENUM (" + ",".join(f"'{i}'" for i in range(16)) + ")")
    con.execute("CREATE OR REPLACE TABLE d AS SELECT i::varchar::lev AS f, i::varchar::lev AS h "
                "FROM range(16) t(i)")
    d = design(con, "~ 0 + f:h")
    check("dense ENUM prediction", lambda: np.max(np.asarray(d @ np.arange(1., 257.))), 256)


def lookup(con):
    con.execute("CREATE OR REPLACE TABLE d AS SELECT * FROM (VALUES (1,1), (2,2), (3,1)) t(x,g)")
    con.execute("CREATE TABLE _xtx_values(k,v1) AS VALUES (1,100), (2,200)")
    d = design(con.table("d"), "~ x", table=None)
    groups = XtX.design_groups(d, "g")
    check("relation lookup", lambda: np.sort(np.asarray(groups @ np.array([3., 4.])).ravel()), [3, 3, 4])


def fusion(con):
    # More than 30 factors forces the scan planner to split the column sums.
    # Each consecutive triple occupies every cell of a 49 x 49 x 49 table.
    keys = [f"f{j}" for j in range(31)]
    items = [f"((i // {49 ** (j % 3)}) % 49)::varchar AS {key}" for j, key in enumerate(keys)]
    con.execute("CREATE OR REPLACE TABLE d AS SELECT " + ", ".join(items) + f" FROM range({49**3}) t(i)")
    d = design(con, "~ " + " + ".join(keys))
    assert d.shape[0] == 49**3  # resolve the layout before counting rows
    start = len(d._log)
    ref = d.sum(axis=0)
    mid = len(d._log)
    out = XtX.design_fuse(a=lambda: d.sum(axis=0), b=lambda: 1)
    np.testing.assert_array_equal(out["a"], ref)
    for label, queries in [("alone", d._log[start:mid]), ("fused", d._log[mid:])]:
        counts = [con.execute("SELECT COUNT(*) FROM (" + q + ")").fetchone()[0] for q in queries]
        print(label, len(queries), "queries,", sum(counts), "rows returned, largest frame", max(counts))


def dialects(con):
    con.execute("CREATE TABLE b(x REAL)")
    con.execute("INSERT INTO b VALUES (2)")
    check("CTE name", lambda: design(con, "~ 0 + x", "b").crossprod(), [[4]])
    con.execute('CREATE TABLE "autoincrement"(x REAL)')
    con.execute('INSERT INTO "autoincrement" VALUES (2)')
    check("table name", lambda: design(con, "~ 0 + x", "autoincrement").crossprod(), [[4]])
    con.execute("CREATE TABLE keys(f TEXT COLLATE NOCASE)")
    con.executemany("INSERT INTO keys VALUES (?)", [("A",), ("a",)] * 2)
    check("factor levels", lambda: design(con, "~ 0 + C(f)", "keys").crossprod(), [[2, 0], [0, 2]])

    # Same projection and grouping shape as R's xtx_c_groupsums().
    con.execute("CREATE TABLE sums(x REAL,g INTEGER,h INTEGER)")
    con.execute("INSERT INTO sums VALUES (1,1,1),(2,1,2),(3,2,1),(4,2,2)")
    sql = ("SELECT g1, g2, SUM(v1) AS v1 "
           "FROM (SELECT (s.g) AS g1, (s.h) AS g2, CAST(s.x AS DOUBLE) AS v1 "
           "FROM (SELECT * FROM sums) AS s WHERE TRUE) AS b GROUP BY GROUPING SETS ((g1), (g2))")
    rows = con.execute(_core.sql_translate("sqlite", sql, [], "")).fetchall()
    check("one active grouping per row", lambda: sum((g is None) != (h is None) for g, h, _ in rows), 4)

    check("group sums", lambda: [[v for _, v in sorted((row[i], row[2]) for row in rows if row[i] is not None)]
                                 for i in (0, 1)], [[3, 7], [4, 6]])

    names = [f"y{i}" for i in range(64)]
    con.execute("CREATE TABLE d(x REAL, " + ", ".join(n + " REAL" for n in names) + ")")
    con.execute("INSERT INTO d VALUES (" + ", ".join(["1"] * 65) + ")")
    d = design(con, "~ x")
    for k in (59, 60):
        check(f"{k} responses", lambda: (d.T @ names[:k]).shape, [2, k])
    for p in (61, 62):
        check(f"{p} predictors", lambda: design(con, "~ " + " + ".join(names[:p])).crossprod().shape, [p + 1, p + 1])


if __name__ == "__main__":
    print("DuckDB", duckdb.__version__, "SQLite", sqlite3.sqlite_version)
    with duckdb.connect(config={"threads": 1}) as con:
        products(con)
        lookup(con)
        fusion(con)
    with closing(sqlite3.connect(":memory:")) as con:
        dialects(con)
