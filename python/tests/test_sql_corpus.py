"""The SQL corpus shared with R (r/inst/sql-corpus, test_sql_corpus.R): checked by results, never by the text of the SQL."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix, duckdb

import XtX
from XtX import _core, _fuse

CORPUS = Path(__file__).resolve().parents[2] / "r" / "inst" / "sql-corpus"
if not CORPUS.exists():
    pytest.skip("the corpus is not in this tree", allow_module_level=True)


def lines(name):
    return [x for x in (CORPUS / name).read_text(encoding="utf-8").split("\n") if x and not x.startswith("# ")]


def cases(name):
    return [pytest.param(*x.split(" | "), id=x.split(" | ")[0]) for x in lines(name)]


@pytest.fixture(scope="module")
def con():
    with duckdb.connect() as c:
        c.execute("SET threads = 1")
        for x in lines("data.sql"):
            c.execute(x)
        yield c


def rows(res):
    """The rows in one order, with 11 digits (NaN and NULL are both missing: pandas and SQLite have only one of them)."""
    def cell(v):
        try:
            return "NULL" if v is None or v is pd.NA or v != v else "%.11g" % float(v)
        except ValueError:
            return str(v)
    return sorted(tuple(map(cell, r)) for r in res)


# xtx_sql_fuse(), xtx_sql_fusible(): a statement and its part of a shared one hold the same rows

def groups():
    out = []
    for x in lines("fuse.txt"):
        if x.startswith("= "):
            n, what = x[2:].split(" | ")
            out.append(pytest.param(int(n), levels := [], sql := [], id=what))
        elif x.startswith("levels"):
            levels += map(int, x.split()[1:])
        else:
            sql.append(x)
    return out


@pytest.mark.parametrize("n, levels, sql", groups())
def test_fused_is_alone(con, n, levels, sql):
    shared, parts = _core.sql_fuse(sql, [levels] * len(sql))
    assert sum(q is not None for q in shared) == n, shared
    for q, part in zip(sql, parts):
        if part is not None:
            alone = con.execute(q).df()
            got = _fuse._part(con.execute(shared[part[0]]).df(), *part[1:])
            assert list(got.columns) == list(alone.columns)
            assert rows(got.itertuples(index=False)) == rows(alone.itertuples(index=False)), shared[part[0]]


@pytest.mark.parametrize("why, sql", cases("refuse.txt"))
def test_fusible(why, sql):
    assert bool(_core.sql_fusible(sql)) == (why == "ok")
    # the check of a scan at the time it is queued reads only its base: the fusion must refuse the rest
    assert (_core.sql_fuse([sql, sql], [[], []])[1] != [None, None]) == (why == "ok")


# the hosts: a request gives what it gives in memory

def run(call, formula, frame, con=None, table=None):
    """A call of requests.txt, on a remote design or (without `con`) on the same rows in memory."""
    remote, stat = con is not None, XtX.design_statistic
    D = design_matrix(formula, con, table=table) if remote else design_matrix(formula, frame)
    p = len(D.columns)

    def key(name):
        return name if remote else frame[name]

    def groups(D, name):
        return XtX.design_groups(D, key(name))

    def mean(y, by=None):
        return stat(y if remote else y[:, None], "mean", by=by)

    def within(y, g):
        m = g @ mean(y, g)
        return y - (m if remote else np.ravel(m))

    names = dict(
        D=D, groups=groups, mean=mean, within=within,
        gram=lambda D, w=None: D.crossprod() if w is None else D.T @ (w[:, None] * D),
        dot=lambda a, b: a.T @ b,
        sums=lambda D: D.sum(),
        statistic=lambda D, what, by, w=None: stat(D, what, by=key(by), weights=w),
        cross=lambda D, a, b: (groups(D, a).T @ groups(D, b)).toarray(),
        fitted=lambda D: D @ (np.arange(1, p + 1) / 8),
        quad=lambda D: XtX.quadratic_diagonal(D, np.eye(p) + 0.5),
        filter=lambda D, keep: D.filter(keep) if remote else design_matrix(formula, frame[keep]),
        rows=lambda x: x.to_frame(keep="id").sort_values("id").iloc[:, -1] if remote else x)
    code = compile(call, call, "eval")
    names |= {x: D.column(x) if remote else frame[x].to_numpy(dtype=float) for x in code.co_names if x not in names}
    return eval(code, names)


def attempt(*args):
    """The result of a call, or the message of its error."""
    try:
        return run(*args)
    except ValueError as e:
        return str(e)


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
@pytest.mark.parametrize("what, table, formula, call, queries, known", [
    pytest.param(*p.values, *[""] * (6 - len(p.values)), id=p.id) for p in cases("requests.txt")])
def test_request(con, what, table, formula, call, queries, known):
    # (in memory, the keys that a DOUBLE would round are text)
    frame = con.execute(f"SELECT * REPLACE (CAST(big AS VARCHAR) AS big, CAST(dec AS DOUBLE) AS dec) FROM {table}").df()
    with np.errstate(invalid="ignore"):
        want = attempt(call, formula, frame)
    con.execute("CALL enable_logging('QueryLog')")
    con.execute("CALL truncate_duckdb_logs()")
    try:
        got = attempt(call, formula, frame, con, table)
    finally:
        log = con.execute("SELECT message FROM duckdb_logs WHERE type = 'QueryLog'").df()["message"]
        con.execute("CALL disable_logging()")
    if isinstance(want, str):
        same = "has missing values" in want and "has missing values" in str(got)
    else:
        a, b = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        same = a.shape == b.shape and np.allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True)
    if hasattr(want, "index") and not isinstance(want, str) and "rows(" not in call:
        same = same and list(map(str, got.index)) == list(map(str, want.index))
    if "Python" in known.split(":")[0]:
        assert not same, "it is right now: delete the known difference of Python in requests.txt"
    else:
        assert same, (got, want)
    log = log[log.str.contains(rf'FROM (?:"\w+"\.)*"?{table}\b') & ~log.str.contains("LIMIT 0$|^DESCRIBE")]
    assert 0 < len(log) <= int(queries.split("/")[-1]), list(log)


def test_names(con):
    names = lines("names.txt")
    words = con.execute("SELECT DISTINCT keyword_name FROM duckdb_keywords() ORDER BY 1").df()["keyword_name"]
    names += [w for w in words if w not in {x.lower() for x in names}]
    columns = ['%d::DOUBLE AS "%s"' % (i, x.replace('"', '""')) for i, x in enumerate(names, 1)]
    con.execute(f"CREATE TABLE names AS SELECT {', '.join(columns)}")
    D = design_matrix("~ 0 + " + " + ".join(f"`{x}`" for x in names), con, table="names")
    assert dict(zip(D.columns, D.sum())) == {x: i for i, x in enumerate(names, 1)}


# xtx_sql_translate(): DuckDB and another database give the same rows (the servers: see test_dialects.py)

@pytest.fixture(scope="module", params=["sqlite", "postgres", "mysql", "mariadb"])
def other(request, con):
    db, at = request.param, os.environ.get("XTX_TEST_" + request.param.upper())
    if db == "sqlite":
        c = sqlite3.connect(":memory:")
        run, many = c.execute, c.executemany
    elif at is None:
        pytest.skip(f"set XTX_TEST_{db.upper()}")
    elif db == "postgres":
        c = pytest.importorskip("psycopg").connect(at, autocommit=True)
        run, many = c.execute, c.cursor().executemany
    else:
        c = pytest.importorskip("sqlalchemy").create_engine(at).connect()
        run = many = c.exec_driver_sql
    table = "xtx_t" + os.environ.get("PYTEST_XDIST_WORKER", "")  # (the workers of pytest-xdist share the server)
    q, mark = "`" if db in ("mysql", "mariadb") else '"', "?" if db == "sqlite" else "%s"
    types = {"DOUBLE": "DOUBLE PRECISION", "VARCHAR": "VARCHAR(20)" + (" CHARACTER SET utf8mb4" if q == "`" else "")}
    columns = [(x, types.get(ty, ty)) for x, ty, *_ in con.execute("DESCRIBE xtx_t").fetchall()]
    run(f"DROP TABLE IF EXISTS {table}")
    run(f"CREATE TABLE {table} (%s)" % ", ".join(f"{q}{x.replace(q, 2 * q)}{q} {ty}" for x, ty in columns))
    many(f"INSERT INTO {table} VALUES (%s)" % ", ".join([mark] * len(columns)), con.execute("SELECT * FROM xtx_t").fetchall())
    yield db, table, lambda sql: run(sql).fetchall()
    run(f"DROP TABLE {table}")
    c.close()


@pytest.mark.parametrize("what, sql", cases("translate.txt"))
def test_translated_is_the_same(con, other, what, sql):
    db, table, run = other
    if "Infinity" in sql and db in ("mysql", "mariadb"):
        pytest.skip("no infinity")
    text = _core.sql_translate(db, sql.replace("xtx_t", table), ["b", "f", "flag"], "btb")
    assert rows(run(text)) == rows(con.execute(sql).fetchall()), text


@pytest.mark.parametrize("db", ["postgres", "spark", "trino", "bigquery"])
@pytest.mark.parametrize("what, sql", cases("translate.txt"))
def test_translated_and_back(con, db, what, sql):
    """No job has Spark, Trino or BigQuery. sqlglot, which knows the SQL of each, writes the translation for DuckDB again."""
    sqlglot = pytest.importorskip("sqlglot")
    text = _core.sql_translate(db, sql, ["b", "f", "flag"], "btb")
    back = sqlglot.transpile(text, read=db, write="duckdb")[0]
    # (functions of Trino that sqlglot leaves)
    con.execute("CREATE OR REPLACE TEMP MACRO is_finite(x) AS isfinite(x); CREATE OR REPLACE TEMP MACRO is_infinite(x) AS isinf(x)")
    assert rows(con.execute(back).fetchall()) == rows(con.execute(sql).fetchall()), text
