"""The rows of a table stay in the database: no operation of a remote design fetches a number of rows that grows with the
table, unless it is asked for a value of each row. (r/inst/tinytest/test_remote_transfer.R)"""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb

import XtX

N, F, G = 40_000, 12, 9  # (rows, and the levels of two factors; qr() reads a sample of 2,000 rows)
B = np.linspace(-1, 1, F + G)


def moments(X, b, y):
    return dict(gram=X.T @ X, score=X.T @ (y - X @ b))


def sandwich(score):
    return dict(meat=score.T @ score)


OPERATIONS = {
    "columns": lambda D: D.columns,
    "n": lambda D: D.n,
    "crossprod": lambda D: D.crossprod(),
    "crossprod, weights": lambda D: D.crossprod(weights="w"),
    "crossprod, scaled": lambda D: (D.column("w") * D).crossprod(),
    "crossprod, filtered": lambda D: D.filter(D.column("w") > 1.5).crossprod(),
    "transpose": lambda D: D.T @ "y",
    "transpose, columns": lambda D: D.T @ (D.column("w") * (D.column("y") - D @ B)),
    "sum": lambda D: D.sum(),
    "mean": lambda D: D.mean(weights="w"),
    "statistic": lambda D: XtX.design_statistic(D, "mean", by="key", weights="w"),
    "varying": lambda D: XtX.design_statistic(D, "varying", by="key"),
    "groups": lambda D: XtX.design_groups(D, "key").T @ D,
    "crossed groups": lambda D: XtX.design_groups(D, "key").T @ XtX.design_groups(D, "f"),
    "gram_diagonal": lambda D: XtX.gram_diagonal(D, weights="w"),
    "quadratic_diagonal": lambda D: XtX.quadratic_diagonal(D, np.eye(F + G)).sum(),
    "a sum of squares": lambda D: ((D.column("y") - D @ B) ** 2).sum(),
    "qr": lambda D: XtX.qr(D).coef("y"),
    "rows not asked for": lambda D: (D @ B, XtX.qr(D).fitted("y"), XtX.quadratic_diagonal(D, np.eye(F + G))),
    "prepared": lambda D: XtX.design_prepare(moments, D, fixed={"y": "y"})(b=B),
    "clustered": lambda D: XtX.design_prepare(moments, D, fixed={"y": "y"}, by="key", then=sandwich)(b=B),
}


@pytest.fixture(scope="module")
def con():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({
        "y": rng.normal(size=N), "x": rng.normal(size=N), "w": rng.uniform(1, 2, N), "key": rng.integers(0, 8, N),
        "f": rng.permutation(np.arange(N) % F).astype(str), "g": rng.permutation(np.arange(N) % G).astype(str)})
    with duckdb.connect(config={"threads": 1}) as c:
        c.execute("CREATE TABLE d AS SELECT * FROM data")
        yield c


def fetched(con, call):
    """Each statement that a call sends, as often as it sends it, and its number of rows: the log of DuckDB, run again."""
    con.execute("CALL enable_logging('QueryLog')")
    con.execute("CALL truncate_duckdb_logs()")
    try:
        call()
    finally:
        log = con.execute("SELECT message FROM duckdb_logs WHERE type = 'QueryLog'").fetchall()
        con.execute("CALL disable_logging()")
    return [(sql, len(con.execute(sql).fetchall())) for (sql,) in log if sql.lstrip().upper().startswith(("SELECT", "WITH", "FROM"))]


@pytest.mark.parametrize("name", OPERATIONS)
def test_few_rows_are_fetched(con, name):
    rows = fetched(con, lambda: OPERATIONS[name](design_matrix("~ x + f + g", con, table="d")))
    assert rows and sum(n for _, n in rows) < N / 10, rows


def test_the_rows_are_counted(con):
    rows = fetched(con, lambda: (design_matrix("~ x + f + g", con, table="d") @ B).to_frame())
    assert max(n for _, n in rows) == N
    # (a statement sent three times gives its rows three times)
    assert fetched(con, lambda: [con.execute("SELECT DISTINCT f FROM d").fetchall() for _ in range(3)]) == [
        ("SELECT DISTINCT f FROM d", F)] * 3
