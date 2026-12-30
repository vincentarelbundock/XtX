"""Source discovery, lookup tables and scans must refer to the same rows."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from formulaic import model_matrix
from formulaic.errors import FormulaSyntaxError

import XtX
from _frames import design_matrix
from XtX._remote_columns import _counter
from XtX._remote_dialects import DialectConnection, _Result


def test_relation_lookup_does_not_read_a_catalog_table():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("CREATE TABLE _xtx_values(k, v1) AS VALUES (1, 100), (2, 200)")
        rel = con.sql("SELECT * FROM (VALUES (1, 1), (2, 2), (3, 1)) AS t(x, g)")
        D = design_matrix("~ x", rel)
        groups = XtX.design_groups(D, "g")
        out = (groups @ np.array([3., 4.])).to_frame(keep="x").sort_values("x")
        np.testing.assert_array_equal(out.iloc[:, 1], [3., 4., 3.])
        assert con.execute("SELECT sum(v1) FROM _xtx_values").fetchall() == [(300,)]
        # nor one of the names that XtX gives next
        n = next(_counter)
        for i in range(1, 9):
            for name in (f"__xtx_lk{n + i:08x}", f"__xtx_lk{n + i:08x}_r"):
                con.execute(f"CREATE TABLE {name} AS SELECT 1 AS k, 100 AS v1")
        out = (groups @ np.array([3., 4.])).to_frame(keep="x").sort_values("x")
        np.testing.assert_array_equal(out.iloc[:, 1], [3., 4., 3.])


def test_relation_lookup_of_many_groups():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        G = 5000
        D = design_matrix("~ x", con.sql(f"SELECT i::DOUBLE AS x, i % {G} AS g FROM range({2 * G}) AS t(i)"))
        z = XtX.design_groups(D, "g") @ np.arange(G)
        np.testing.assert_allclose(D.T @ z, [G * (G - 1), sum(i * (i % G) for i in range(2 * G))])
        assert max(map(len, D._log)) < 5000  # (the values are not in the statements)


@pytest.mark.parametrize("key", [
    "x > 1", "x::INTEGER", "x::HUGEINT * 100000000000000000000", "(x / 4)::DECIMAL(9, 3)", "x / 3",
    "x::INTEGER::VARCHAR || ' é'';'", "DATE '2020-01-01' + x::INTEGER",
    "TIMESTAMP '2020-01-01 10:00:00.5' + to_hours(x::INTEGER)",
    "(ARRAY['b', 'a', 'c'])[x::INTEGER + 1]::ENUM('b', 'a', 'c')",
    "CASE WHEN x > 1 THEN 'Infinity'::DOUBLE ELSE x END",
])
def test_lookup_by_keys_of_any_type(key):
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute(f"CREATE TABLE d AS SELECT x, {key} AS g FROM (VALUES (0.::DOUBLE), (1), (2), (2)) AS t(x)")
        for D in (design_matrix("~ x", con, table="d"), design_matrix("~ x", con.table("d"))):
            g = XtX.design_groups(D, "g")
            means = (g @ (g.T @ "x" / g.counts)).to_frame(keep="x").sort_values("x").iloc[:, 1]
            np.testing.assert_array_equal(means, [.5, .5, 2, 2] if key == "x > 1" else [0, 1, 2, 2])


@pytest.mark.parametrize("name", ["b", "C", "autoincrement", 'a"b'])
def test_sqlite_source_in_ctes(name):
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute('ATTACH DATABASE ? AS "A Db"', (":memory:",))
        for schema, x in [("A Db", 2), ("main", 3), ("temp", 4)]:
            ref = '"%s"."%s"' % (schema, name.replace('"', '""'))
            con.execute(f"CREATE TABLE {ref}(x REAL)")
            con.executemany(f"INSERT INTO {ref} VALUES (?)", [(x,), (x,)])
            # Unqualified names prefer temp, then main, then attached databases.
            D = design_matrix("~ 0 + x", con, table=name)
            np.testing.assert_array_equal(D.crossprod(), [[2 * x**2]])
        Q = design_matrix("~ 0 + x", con, table=f"A Db.{name}")
        np.testing.assert_array_equal(Q.crossprod(), [[8]])


@pytest.mark.parametrize("context", [0, {}, {"a": 1}])
def test_sqlite_dot_expansion_reads_the_current_columns(context):
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute('CREATE TABLE "My Table" (x INTEGER)')
        con.execute('INSERT INTO "My Table" VALUES (3)')
        D = model_matrix("~ .", con, context=context, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "My Table"})
        assert D.columns == ["Intercept", "x"]
        # A materializer that read the columns before a change and is still alive.
        held = XtX.FormulaicMaterializer(con, context, table="My Table")
        assert list(held.data_context) == ["x"]
        # A traceback can keep the failed parser alive across a schema change.
        with pytest.raises(FormulaSyntaxError) as error:
            model_matrix("~ . + (", con, context=context, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "My Table"})
        con.execute('ALTER TABLE "My Table" ADD COLUMN y REAL')
        other = model_matrix("~ .", con, context=context, materializer=XtX.FormulaicMaterializer,
                             materializer_params={"table": "My Table"})
        assert other.columns == ["Intercept", "x", "y"]
        for m in (XtX.FormulaicMaterializer(con, context, table="My Table"), held):
            assert m.get_model_matrix("~ .").columns == ["Intercept", "x", "y"]
        assert error.traceback


def test_a_formula_without_a_dot_reads_the_columns_once():
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(x REAL, y REAL)")
        con.execute("INSERT INTO d VALUES (3, 2)")
        statements = []
        con.set_trace_callback(statements.append)
        D = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
        assert D.columns == ["Intercept", "x"]
        assert sum("pragma_table_xinfo(" in sql for sql in statements) == 1


def test_a_dot_takes_one_connection_of_an_engine(tmp_path):
    sa = pytest.importorskip("sqlalchemy")
    engine = sa.create_engine(f"sqlite:///{tmp_path}/d.db", poolclass=sa.QueuePool, pool_size=1, max_overflow=0,
                              pool_timeout=1)
    with engine.begin() as con:
        con.exec_driver_sql("CREATE TABLE d(x REAL)")
        con.exec_driver_sql("INSERT INTO d VALUES (3)")
    D = model_matrix("~ .", engine, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
    np.testing.assert_array_equal(D.crossprod(), [[1, 3], [3, 9]])


def test_postgres_metadata_and_execution_agree(monkeypatch):
    con = DialectConnection(object(), "postgres")
    queries = []

    def metadata(sql):
        queries.append(sql)
        return _Result(["attname", "format_type"], iter([("x", "real", "MySchema")]))

    monkeypatch.setattr(con, "_run", metadata)
    select, types = con.source("MySchema.MyTable")
    assert types == {"x": "DOUBLE"}
    assert con.translate(select) == 'SELECT * FROM "MySchema"."MyTable"'
    assert '''CAST('"MySchema"."MyTable"' AS regclass)''' in queries[0]


@pytest.mark.parametrize("ty", ["BIGINT", "UBIGINT", "HUGEINT", "UHUGEINT", "DECIMAL(38, 3)"])
def test_exact_expression_and_retained_keys(ty):
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute(f"""CREATE TABLE d AS SELECT (9007199254740992 + i % 2)::{ty} AS k,
                        i % 2 + 1 AS x, i + 1 AS w, (i // 2)::VARCHAR AS f FROM range(4) t(i)""")
        for D in (design_matrix("~ 0 + x + f", con, table="d"), design_matrix("~ 0 + x + f", con.table("d"))):
            ids = D.column("x").to_frame(keep="k").k
            assert set(ids) == {2**53, 2**53 + 1}
            for key in ("k", "s.k", "(k)", D.column("k")):
                for stat, weights in (("sum", None), ("mean", "w")):
                    before = len(D._log)
                    out = XtX.design_statistic(D, stat, by=key, weights=weights)
                    assert list(out.index) == [2**53, 2**53 + 1]
                    expected = [[2, 1, 1], [4, 1, 1]] if weights is None else [[1, .25, .75], [2, 1/3, 2/3]]
                    np.testing.assert_allclose(out.values, expected)
                    assert len(D._log) - before <= 2


def test_sqlite_generated_columns_and_row_extrema():
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE d(x REAL, u REAL AS (x+1) VIRTUAL, v REAL AS (x*x) STORED)")
        con.executemany("INSERT INTO d(x) VALUES (?)", [(4,), (2,), (1,), (9,)])
        D = model_matrix("~ .", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
        assert list(D.columns) == ["Intercept", "x", "u", "v"]
        np.testing.assert_array_equal(D.sum(), [4, 16, 20, 102])
        X = design_matrix("~ 1", con, table="d")
        x = X.column("x")[:, None]
        for op in (x.max, x.min):
            np.testing.assert_array_equal(np.sort(op(axis=1).to_numpy()), [1, 2, 4, 9])
        for fn in ("greatest", "least"):
            np.testing.assert_array_equal(X.T @ f"{fn}(x)", [16])
        assert X.n == 4
        assert np.isnan(X.mean(weights="(NULL)")).all()
