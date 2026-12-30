"""Source discovery, lookup tables and scans must refer to the same rows."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from formulaic import model_matrix
from formulaic.errors import FormulaSyntaxError

import XtX
from _frames import design_matrix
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


@pytest.mark.parametrize("name", ["b", "C", "autoincrement", 'a"b'])
def test_sqlite_source_in_ctes(name):
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute('ATTACH DATABASE ? AS "A Db"', (":memory:",))
        for schema, x in [("A Db", 2), ("main", 3), ("temp", 4)]:
            ref = '"%s"."%s"' % (schema, name.replace('"', '""'))
            con.execute(f"CREATE TABLE {ref}(x REAL)")
            con.executemany(f"INSERT INTO {ref} VALUES (?)", [(x,), (x,)])
            # Unqualified names prefer temp, then main, then attached databases.
            for mode in (False, True):
                D = design_matrix("~ 0 + x", con, table=name, compress=mode)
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


def test_postgres_metadata_and_execution_agree(monkeypatch):
    con = DialectConnection(object(), "postgres")
    queries = []

    def metadata(sql):
        queries.append(sql)
        return _Result(["attname", "format_type"], iter([("x", "real")]))

    monkeypatch.setattr(con, "_run", metadata)
    select, types = con.source("MySchema.MyTable")
    assert types == {"x": "DOUBLE"}
    assert con.translate(select) == 'SELECT * FROM "MySchema"."MyTable"'
    assert '''CAST('"MySchema"."MyTable"' AS regclass)''' in queries[0]
