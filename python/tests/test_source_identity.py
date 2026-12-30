"""A remote design keeps its data: the file or the table that it was made on, and not another one that takes its name
later. (r/inst/tinytest/test_source_identity.R)"""

import os
import sqlite3

import numpy as np
import pytest
from formulaic import model_matrix

import XtX
from XtX import _core
from XtX._remote_source import _full_path
from _frames import design_matrix

duckdb = pytest.importorskip("duckdb")


def _total(D):
    return D.sum()[-1]  # (the last column is x)


def _values(con, name, *values, kind="TABLE"):
    con.execute(f"CREATE {kind} {name} AS SELECT unnest({[float(v) for v in values]}) AS x")


@pytest.fixture
def con():
    with duckdb.connect() as con:
        yield con


@pytest.fixture
def folders(tmp_path, con, monkeypatch):
    """Two folders with files of the same names. The working directory is the first."""
    here, there = tmp_path / "he[r]e", tmp_path / "there"
    for folder, names in ((here, {"d": 1, "x1": 2, "x[1]": 4, "b [z]": 8}), (there, {"d": 100, "x1": 200})):
        folder.mkdir()
        for name, value in names.items():
            con.execute(f"COPY (SELECT {value}::DOUBLE AS x) TO '{folder / name}.parquet' (FORMAT parquet)")
    monkeypatch.chdir(here)
    return here, there


@pytest.mark.parametrize("paths, total", [
    ("d.parquet", 1), ("d*.parquet", 1), (["d.parquet", "x1.parquet"], 3), ("../he[[]r]e/x?.parquet", 2)])
def test_a_relative_path_keeps_its_meaning(folders, paths, total):
    D = design_matrix("~ x", paths)
    os.chdir(folders[1])
    assert _total(D) == total


@pytest.mark.parametrize("name, total", [("x[1].parquet", 4), ("b [z].parquet", 8)])
def test_the_name_of_a_file_is_not_a_pattern(folders, name, total):
    assert _total(design_matrix("~ x", name)) == total
    assert _total(design_matrix("~ x", folders[0] / name)) == total
    assert _total(model_matrix("~ .", name, materializer=XtX.FormulaicMaterializer)) == total  # (reads the names first)


def test_a_complete_path_or_url_stays_as_it_is(folders):
    for p in ("s3://b/*.parquet", "https://h/f.parquet", "/no/such/*.parquet", "C:/no/*.parquet", "~/no/such.parquet"):
        assert _full_path(p) == p


NEW = ["CREATE TEMP TABLE d AS SELECT 100.0::DOUBLE AS x", "CREATE TEMP VIEW d AS SELECT 100.0::DOUBLE AS x",
       "CREATE SCHEMA s; CREATE TABLE s.d AS SELECT 100.0::DOUBLE AS x; USE s"]


@pytest.mark.parametrize("new", NEW, ids=["temporary table", "temporary view", "USE"])
@pytest.mark.parametrize("relation", [False, True])
@pytest.mark.parametrize("kind", ["TABLE", "VIEW"])
def test_a_new_table_does_not_take_the_place_of_the_table(con, new, relation, kind):
    _values(con, "d", 1, 2, 3, kind=kind)
    D = design_matrix("~ x", con.table("d")) if relation else design_matrix("~ x", con, table="d")
    con.execute(new)
    assert _total(D) == 6 and D.n == 3
    assert _total(design_matrix("~ x", con, table="d")) == 100


@pytest.mark.parametrize("kind", ["TABLE", "VIEW"])
def test_a_temporary_table_that_hides_the_table_of_a_view(con, kind):
    """DuckDB reads "d" in the text of a view or a query as the temporary table made later."""
    _values(con, "d", 1, 2, 3)
    con.execute("""CREATE SCHEMA s1; CREATE TABLE s1.d AS SELECT 7.0::DOUBLE AS x; CREATE VIEW vd AS SELECT * FROM d;
        CREATE VIEW vv AS SELECT x + 1 AS x FROM main.vd; CREATE VIEW vs AS SELECT x FROM s1.d; CREATE TABLE x AS SELECT 1 AS a""")
    # (hidden, then not: another schema, and a name in three parts)
    sources = [("vd", 6), (con.table("vv"), 9), (con.sql("SELECT x FROM d WHERE x > 1"), 5), ("vs", 7),
               (con.table("vs"), 7), (con.sql("SELECT x FROM memory.main.d"), 6)]
    designs = [design_matrix("~ x", con, table=t) if isinstance(t, str) else design_matrix("~ x", t) for t, _ in sources]
    con.execute("CREATE TEMP TABLE x AS SELECT 5 AS a")  # (the name of a column of the queries)
    con.execute("DROP TABLE temp.x")

    def right(k=0):
        assert [_total(D) for D in designs[k:]] == [v for _, v in sources[k:]]

    right()
    con.execute("USE s1")  # (the text of a query, and not that of a view, names another table then)
    assert [_total(D) for D in designs[:2]] == [6, 9]
    with pytest.raises(Exception, match="make the design again"):
        _total(designs[2])
    con.execute("USE main")
    right()
    con.execute(f"CREATE TEMP {kind} d AS SELECT 100.0::DOUBLE AS x")
    right(3)
    for D in designs[:3]:
        with pytest.raises(Exception, match=r"names these tables: ([^.]*, )?d[,.].*make the design again"):
            _total(D)
    over = design_matrix("~ x", con, table="vd")
    assert _total(over) == 100
    con.execute(f"DROP {kind} temp.d")
    right()
    with pytest.raises(Exception, match="make the design again"):
        _total(over)


def test_the_name_of_a_relation(con):
    con.execute('CREATE SCHEMA "S.1"')
    _values(con, '"S.1"."d""q"', 1, 2)
    _values(con, "main.d", 5)
    D = design_matrix("~ x", con.table('"S.1"."d""q"'))
    con.execute('CREATE TEMP TABLE "d""q" AS SELECT 7.0 AS x')
    assert _total(D) == 3
    assert _total(design_matrix("~ x", con.sql("SELECT x + 1 AS x FROM d"))) == 6
    assert _total(design_matrix("~ x", con.table("d").filter("x > 9"))) == 0


def test_a_temporary_table_in_place_of_another_one(con):
    con.execute("CREATE TABLE one AS SELECT 1.0 AS x; CREATE TABLE two AS SELECT 2.0 AS x")
    con.execute("CREATE VIEW pair AS SELECT one.x + 100 * two.x AS x FROM one, two; CREATE TEMP TABLE one AS SELECT 10.0 AS x")
    D = design_matrix("~ x", con, table="pair")
    assert _total(D) == 210
    con.execute("DROP TABLE temp.one; CREATE TEMP TABLE two AS SELECT 20.0 AS x")
    with pytest.raises(Exception, match="make the design again"):
        _total(D)


def test_the_catalog_has_the_table_that_duckdb_reads(con):
    con.execute("ATTACH ':memory:' AS db2; CREATE SCHEMA s1; CREATE SCHEMA db2.s1")
    places = ["memory.main", "memory.s1", "db2.main", "db2.s1"]
    names = [["d"], ["main", "d"], ["s1", "d"], ["db2", "d"], ["temp", "d"], ["memory", "d"], ["MEMORY", "S1", "D"]]
    paths = [f"USE {p}" for p in places] + ["SET search_path = 's1,main'"]
    rng, found = np.random.default_rng(1), 0

    def read(parts):
        return con.execute("SELECT v FROM " + ".".join(f'"{p}"' for p in parts)).fetchall()

    for _ in range(30):
        con.execute("USE memory.main; DROP TABLE IF EXISTS temp.d")
        for p in places:
            con.execute(f"DROP TABLE IF EXISTS {p}.d")
            if rng.random() < 0.5:
                con.execute(f"CREATE TABLE {p}.d AS SELECT '{p}' AS v")
        if rng.random() < 0.3:
            con.execute("CREATE TEMP TABLE d AS SELECT 'temp' AS v")
        con.execute(paths[rng.integers(len(paths))])
        for parts in names:
            at = con.execute(_core.sql_text("catalog", parts)).fetchall()
            if len(at) == 1:
                found += 1
                assert read(at[0][:3]) == read(parts)
    assert found > 50


@pytest.mark.parametrize("database", ["sqlite", "postgres"])
def test_a_new_table_on_another_database(database):
    if database == "sqlite":
        con = sqlite3.connect(":memory:")
    elif "XTX_TEST_POSTGRES" in os.environ:
        con = pytest.importorskip("psycopg").connect(os.environ["XTX_TEST_POSTGRES"])  # (never committed)
    else:
        pytest.skip("XTX_TEST_POSTGRES is not set")
    con.execute("CREATE TABLE xtx_id AS SELECT CAST(1 AS DOUBLE PRECISION) AS x")
    D = design_matrix("~ x", con, table="xtx_id")
    con.execute("CREATE TEMP TABLE xtx_id AS SELECT CAST(100 AS DOUBLE PRECISION) AS x")
    assert _total(D) == 1
    assert _total(design_matrix("~ x", con, table="xtx_id")) == 100
    con.rollback()
    con.close()
