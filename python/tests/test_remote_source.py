"""Remote designs on Parquet files, and the products of a weighted regression on a remote design."""

import threading

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX
from XtX import _reduce, _remote, _remote_source
from _frames import design_matrix, moments

duckdb = pytest.importorskip("duckdb")

RTOL = 1e-12


def _frame(n=300, seed=3, na=False):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "y": rng.normal(size=n),
        "x": rng.normal(size=n),
        "z": rng.uniform(0.5, 2.0, size=n),
        "f": rng.choice(["a", "b", "c"], size=n),
        "w": rng.uniform(0.5, 2.0, size=n),
    })
    if na:
        d.loc[rng.choice(n, 15, replace=False), "x"] = np.nan
        d.loc[rng.choice(n, 10, replace=False), "f"] = None
    return d


def _write(d, path):
    c = duckdb.connect()
    c.register("d", d)
    c.execute(f"COPY d TO '{path}' (FORMAT PARQUET)")
    c.close()
    # what the in-memory design sees: the file as DuckDB reads it
    c = duckdb.connect()
    out = c.execute(f"SELECT * FROM read_parquet('{path}')").df()
    c.close()
    return out


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) <= rtol * max(np.nanmax(np.abs(b)), 1e-300)


@pytest.fixture
def files(tmp_path):
    d = _frame()
    a, b = d.iloc[:120], d.iloc[120:]
    ma = _write(a, tmp_path / "part1.parquet")
    mb = _write(b, tmp_path / "part2.parquet")
    return tmp_path, pd.concat([ma, mb], ignore_index=True)


@pytest.mark.parametrize("formula", ["y ~ x + z", "y ~ f * x", "y ~ 0 + f + np.log(z)"])
def test_parquet_forms_equal_memory(files, formula):
    path, mem = files
    M = design_matrix(formula, mem)
    for src in (str(path / "*.parquet"), [str(path / "part1.parquet"), str(path / "part2.parquet")],
                path / "part1.parquet" if False else str(path / "part*.parquet")):
        R = design_matrix(formula, src)
        assert isinstance(R, XtX._remote.RemoteDesign)
        assert R.columns == M.columns and R.n == M.n
        _close(R.crossprod(), M.crossprod())
        _close(R.T @ "y", M.T @ mem["y"].to_numpy())
        _close(R.T @ (R.column("w")[:, None] * R), M.T @ (mem["w"].to_numpy()[:, None] * M))


def test_single_path_and_pathlike(files):
    path, _ = files
    one = design_matrix("y ~ x", str(path / "part1.parquet"))
    assert one.n == 120
    assert design_matrix("y ~ x", path / "part1.parquet").n == 120


def test_missing_values_in_files(tmp_path):
    mem = _write(_frame(na=True), tmp_path / "a.parquet")
    R = design_matrix("y ~ f + x", str(tmp_path / "a.parquet"))
    M = design_matrix("y ~ f + x", mem)
    assert R.n == M.n
    _close(R.crossprod(), M.crossprod())


def test_statement_is_rs(files):
    path, _ = files
    p = str(path / "part1.parquet")
    R = design_matrix("y ~ x", p)
    assert R._source == "SELECT * FROM read_parquet(['%s'])" % p
    R = design_matrix("y ~ x", ["it's.parquet", "b.parquet"][:0] or [p, p])
    assert R._source == "SELECT * FROM read_parquet(['%s', '%s'])" % (p, p)


def test_parquet_errors(files, tmp_path):
    path, _ = files
    with pytest.raises(ValueError, match="Give `table` only with a connection"):
        design_matrix("y ~ x", str(path / "*.parquet"), table="d")
    with pytest.raises(Exception):  # no such file
        design_matrix("y ~ x", str(tmp_path / "nothing*.parquet"))


def test_private_connection_belongs_to_the_design(files):
    import gc
    import weakref

    from formulaic import model_matrix

    path, _ = files

    def fit():  # (formulaic reads the variables of this function, among them the design)
        R = model_matrix("y ~ x + f", str(path / "*.parquet"), materializer=XtX.FormulaicMaterializer)
        R.rhs.crossprod()
        return weakref.ref(R.rhs._con), R.lhs

    gc.collect()
    gc.disable()
    try:
        con, y = fit()
        assert con() is not None and np.isfinite(y.sum())
        del y
        assert con() is None  # (without the garbage collector)
    finally:
        gc.enable()


# -- X'WX, X'Wy and y'Wy --------------------------------------------------------


@pytest.fixture
def table():
    c = duckdb.connect()
    d = _frame(na=True)
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    yield c, c.execute("SELECT * FROM d").df()
    c.close()


@pytest.mark.parametrize("formula", ["y ~ x + z", "y ~ f * x", "y ~ 0 + f + x"])
@pytest.mark.parametrize("weighted", [False, True])
def test_moments_equal_memory(table, formula, weighted):
    con, mem = table
    R = design_matrix(formula, con, table="d")
    # the rows the design uses
    keep = mem[["x", "f"]].notna().all(axis=1) if "f" in formula else mem["x"].notna()
    if "x" not in formula:
        keep = mem["f"].notna()
    use = mem[keep].reset_index(drop=True)
    M = design_matrix(formula, use)
    z, w = use["y"].to_numpy(), (use["w"].to_numpy() if weighted else None)
    want = moments(M, z, weights=w)
    got = moments(R, "y", weights="w" if weighted else None)
    for k in ("xtx", "xty", "yty"):
        _close(got[k], want[k])
    assert got["xty"].shape == want["xty"].shape


def test_moments_sql_expression(table):
    con, mem = table
    R = design_matrix("y ~ f + z", con, table="d")
    use = mem[mem["f"].notna()].reset_index(drop=True)
    M = design_matrix("y ~ f + z", use)
    z = (np.exp(use["y"]) + use["z"]).to_numpy()
    want = moments(M, z, weights=use["w"].to_numpy())
    got = moments(R, "exp(s.y) + s.z", weights="w * 1")
    for k in ("xtx", "xty", "yty"):
        _close(got[k], want[k])


def test_moments_missing_response(table):
    con, _ = table
    con.execute("UPDATE d SET y = NULL WHERE f IS NOT NULL AND rowid = (SELECT MIN(rowid) FROM d WHERE f IS NOT NULL)")
    R = design_matrix("y ~ f + z", con, table="d")
    got = moments(R, "y")
    assert np.isnan(got["yty"]) and np.isnan(got["xty"]).all()
    assert not np.isnan(got["xtx"]).any()


def test_moments_on_parquet(files):
    path, mem = files
    R = design_matrix("y ~ f + x", str(path / "*.parquet"))
    M = design_matrix("y ~ f + x", mem)
    want = moments(M, mem["y"].to_numpy(), weights=mem["w"].to_numpy())
    got = moments(R, "y", weights="w")
    for k in ("xtx", "xty", "yty"):
        _close(got[k], want[k])


def test_moments_errors(table):
    con, mem = table
    R = design_matrix("y ~ x", con, table="d")
    with pytest.raises(TypeError):
        moments(R, mem["y"].to_numpy())


def test_moments_weighted_products_extremes():
    # the products of the scan, as in memory: a zero weight on a huge response or column adds nothing (0 * Inf is
    # NaN), a tiny weight its representable product; a missing weight (NULL or NaN) makes the sums missing, and a NaN
    # sum is not read as 0
    c = duckdb.connect()
    d = pd.DataFrame({"y": [1., 3., 1e200], "x": [1., 2., 1e200], "w": [1., 1., 0.], "t": [1., 1., 1e-300],
                      "n": [1., None, 1.], "nan": [1., np.nan, 1.], "u": [np.inf, -np.inf, 1.]})
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    c.execute("UPDATE d SET nan = CAST('NaN' AS DOUBLE) WHERE y = 3")
    for f in ("y ~ 1", "y ~ x"):
        R = design_matrix(f, c, table="d")
        M = design_matrix(f, d)
        for w in ("w", "t"):
            got = moments(R, "y", weights=w)
            want = moments(M, d["y"].to_numpy(), weights=d[w].to_numpy())
            for k in ("xtx", "xty", "yty"):
                np.testing.assert_allclose(got[k], want[k], rtol=1e-14, err_msg=f"{f} {w} {k}")
        for w in ("n", "nan"):
            got = moments(R, "y", weights=w)
            assert np.isnan(got["yty"]) and np.isnan(got["xty"]).all()
    assert moments(design_matrix("y ~ 1", c, table="d"), "y", weights="w")["yty"] == 10.0
    mu = moments(design_matrix("y ~ 1", c, table="d"), "u")
    assert np.isnan(mu["xty"][0]) and mu["yty"] == np.inf
    c.close()


def test_moments_nonfinite_sums():
    # y'Wy is Inf - Inf; an exact zero factor gives a zero term (not (w x) y = Inf * 0)
    c = duckdb.connect()
    d = pd.DataFrame({"y": [1e200, 1e200], "v": [2., -1.], "z": [0., 1.], "x": [1e200, 1.], "wz": [1e200, 1.]})
    c.register("df", d)
    c.execute("CREATE TABLE d AS SELECT * FROM df")
    R = design_matrix("~ 1", c, table="d")
    assert np.isnan(moments(R, "y", weights="v")["yty"])
    Rx = design_matrix("z ~ x", c, table="d")
    np.testing.assert_array_equal(moments(Rx, "z", weights="wz")["xty"], [1., 1.])
    c.close()


def test_moments_extreme_product_in_range():
    # x z = 2^-1040 (subnormal, exact) times w = 2^1020 is 2^-20, as in memory (not w x first: Inf)
    c = duckdb.connect()
    d = pd.DataFrame({"z": [2.0**-1060], "x": [2.0**20], "w": [2.0**1020]})
    c.register("df", d)
    R = design_matrix("z ~ 0 + x", c, table="df")
    got = moments(R, "z", weights="w")["xty"]
    want = moments(design_matrix("z ~ 0 + x", d), d["z"].to_numpy(), weights=d["w"].to_numpy())["xty"]
    assert got[0] == 2.0**-20 and got[0] == want[0]
    c.close()


def test_moments_zero_weight_on_overflowing_interaction():
    # x u = Inf on finite factors: a zero weight gives NaN, as in memory (0 * Inf), not 0
    c = duckdb.connect()
    d = pd.DataFrame({"x": [1e200], "u": [1e200], "w": [0.0], "y": [1.0]})
    c.register("df", d)
    got = moments(design_matrix("y ~ 0 + x:u", c, table="df"), "y", weights="w")
    M, w = design_matrix("y ~ 0 + x:u", d), d["w"].to_numpy()
    for v in (got["xtx"], got["xty"], M.T @ (w[:, None] * M), M.T @ (w * d["y"].to_numpy())):
        assert np.isnan(v).all()
    c.close()


def test_moments_empty_table_sums_are_zero():
    # a table emptied before its rows are read: the sums of no rows are 0 (SQL NULL read as 0), not NaN; a NaN in the
    # data still makes its sums NaN; a design that has counted its rows refuses another count
    c = duckdb.connect()
    c.execute("CREATE TABLE d (y DOUBLE, x DOUBLE, w DOUBLE, f VARCHAR)")
    c.execute("INSERT INTO d VALUES (1, 2, 1, 'a'), (2, 3, 2, 'b')")
    Rs = [design_matrix(f, c, table="d") for f in ("y ~ 1", "y ~ x", "y ~ x + f")]
    for R in Rs:
        assert R.p > 0  # finish reading the original factor levels
    c.execute("DELETE FROM d")
    for R in Rs[:2]:
        m = moments(R, "y", weights="w")
        for k in ("xtx", "xty", "yty"):
            assert np.all(np.asarray(m[k]) == 0.0), k
    for R in Rs:
        assert R.n == (0 if R is not Rs[2] else 2)
    with pytest.raises(RuntimeError, match="gave 0 rows, and 2 before"):
        moments(Rs[2], "y", weights="w")
    c.execute("INSERT INTO d VALUES (CAST('NaN' AS DOUBLE), 2.0, 1.0, 'a')")
    m = moments(design_matrix("y ~ 1", c, table="d"), "y", weights="w")
    assert np.isnan(m["xty"][0]) and np.isnan(m["yty"])
    c.close()


def test_moments_infinite_weight_on_underflowing_product():
    # x x = 0 (underflow) with w = Inf: weight first, (w x) x = Inf, as in memory (not 0 * Inf = NaN)
    c = duckdb.connect()
    d = pd.DataFrame({"x": [1e-200], "w": [np.inf], "y": [1e-200]})
    c.register("df", d)
    got = moments(design_matrix("y ~ 0 + x", c, table="df"), "y", weights="w")
    M, w = design_matrix("y ~ 0 + x", d), d["w"].to_numpy()
    assert got["xtx"][0, 0] == (M.T @ (w[:, None] * M))[0, 0] == np.inf
    assert got["xty"][0] == (M.T @ (w * d["y"].to_numpy()))[0] == np.inf and got["yty"] == np.inf
    c.close()


def test_moments_design_column_rounded_to_zero():
    # a = b = 2^-600: a:b is 0 in memory, so X'Wy is 0 with y = 2^800, w = 2^-100 (not a b y w = 2^-500)
    c = duckdb.connect()
    d = pd.DataFrame({"a": [2.0**-600], "b": [2.0**-600], "y": [2.0**800], "w": [2.0**-100]})
    c.register("df", d)
    got = moments(design_matrix("y ~ 0 + a:b", c, table="df"), "y", weights="w")
    want = moments(design_matrix("y ~ 0 + a:b", d), d["y"].to_numpy(), weights=d["w"].to_numpy())
    assert got["xty"][0] == 0.0 and want["xty"][0] == 0.0 and got["xtx"][0, 0] == 0.0
    c.close()


def _relation_matrix(formula, relation):
    from formulaic import model_matrix

    m = model_matrix(formula, relation, materializer=XtX.FormulaicMaterializer)
    return getattr(m, "rhs", m).__wrapped__


def test_a_source_drawn_again_by_each_query_is_refused():
    # X'X and X'y would come from different rows
    c = duckdb.connect()
    c.execute("CREATE TABLE d AS SELECT i::DOUBLE AS x, 2 * i + 1 AS y FROM range(100) t(i)")
    for name, sql in {
        "sampled": "SELECT * FROM d USING SAMPLE 10%",
        "tabled": "SELECT * FROM d TABLESAMPLE RESERVOIR(10 ROWS)",
        "chosen": "SELECT * FROM d WHERE random() < .5",
        "over it": "SELECT x, y FROM sampled WHERE x > 1",
        "above": 'SELECT * FROM "over it"',
        "keyed": "SELECT *, uuid() AS u FROM d",
    }.items():
        c.execute(f'CREATE VIEW "{name}" AS {sql}')
        with pytest.raises(ValueError, match=f"^{name} gives other rows"):
            design_matrix("y ~ x", c, table=name)
        for relation in (c.sql(sql), c.table(f'"{name}"'), c.table(f'"{name}"').filter("x > 3")):
            with pytest.raises(ValueError, match="^The relation gives other rows"):
                _relation_matrix("y ~ x", relation)
    c.execute("CREATE VIEW plain AS SELECT x AS random, y AS sample, 'using sample random()' AS uuid FROM d")
    assert design_matrix("sample ~ random", c, table="plain").n == 100
    assert _relation_matrix("~ x", c.sql("SELECT * FROM d WHERE x >= 50")).n == 50


def test_rows_that_change_between_queries_are_refused():
    c = duckdb.connect()
    c.execute("CREATE TABLE d AS SELECT i::DOUBLE AS x FROM range(100) t(i)")
    D = design_matrix("~ x", c, table="d")
    assert D.crossprod()[0, 0] == 100
    c.execute("INSERT INTO d VALUES (1)")
    with pytest.raises(RuntimeError, match="gave 101 rows, and 100 before"):
        D.crossprod()
    assert design_matrix("~ x", c, table="d").n == 101


def test_threads_share_a_connection_and_a_design():
    con = duckdb.connect()
    con.register("frame", _frame())
    con.execute("CREATE TABLE d AS SELECT * FROM frame")

    def design():
        return design_matrix("x + f", con, table="d")

    shared, errors = design(), []
    expected = [f(design()) for f in (lambda D: D.crossprod(), lambda D: D.T @ D.column("y"), lambda D: D.sum())]
    start = threading.Barrier(4)

    def work(D):
        start.wait()
        try:
            for _ in range(8):
                for f, e in zip((lambda: D.crossprod(), lambda: D.T @ D.column("y"), lambda: D.sum()), expected):
                    _close(f(), e, 1e-9)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=work, args=(D,)) for D in (shared, shared, design(), design())]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_a_design_does_not_keep_its_statements(monkeypatch):
    con = duckdb.connect()
    con.register("frame", _frame())
    con.execute("CREATE TABLE d AS SELECT * FROM frame")
    monkeypatch.setattr(_remote, "_LOG_SQL", False)
    D = design_matrix("x + f", con, table="d")
    D.crossprod()
    assert len(D._log) == 0


def _designs(con, source):
    """A design of each of two tables, whose X'X differ, on the connection `con`."""
    for k in (1, 2):
        con.execute(f"CREATE TABLE t{k} AS SELECT range * {k} AS x FROM range(5)")
    if source == "name":
        return [design_matrix("x", con, table=f"t{k}") for k in (1, 2)]
    make = con.table if source == "table" else lambda t: con.sql(f"SELECT * FROM {t}")
    return [design_matrix("x", make(f"t{k}")) for k in (1, 2)]


@pytest.mark.parametrize("source", ["name", "table", "sql"])
def test_no_statement_between_a_statement_and_its_rows(source, monkeypatch):
    """The second design asks for its product when the first has sent its statement and has not read its rows."""
    con = duckdb.connect()
    first, second = _designs(con, source)
    for D in (first, second):
        assert D.crossprod().shape == (2, 2)  # (what a design reads once)
    sent, held, overlap = threading.Event(), threading.Event(), []

    class Slow:
        """The connection of a design, that stops the first design between its statement and its rows."""

        def __init__(self, con):
            self.con = con

        def __getattr__(self, name):
            return getattr(self.con, name)

        def execute(self, sql):
            result = self.con.execute(sql)
            if threading.current_thread().name == "second":
                sent.set()
            else:
                held.set()
                overlap.append(sent.wait(1))  # (in turn, the second statement waits for these rows)
            return result

    lock = _remote_source.in_turn
    monkeypatch.setattr(_remote, "in_turn", lambda c: lock(c.con if isinstance(c, Slow) else c))
    monkeypatch.setattr(_remote, "_drop_unused", lambda c: None)
    out = {}
    for D in (first, second):
        monkeypatch.setattr(D.__wrapped__, "_con", Slow(D._con))

    def ask():
        assert held.wait(30)
        out["second"] = second.crossprod()

    other = threading.Thread(target=ask, name="second")
    other.start()
    out["first"] = first.crossprod()
    other.join(60)
    np.testing.assert_allclose(out["first"], [[5, 10], [10, 30]])
    np.testing.assert_allclose(out["second"], [[5, 20], [20, 120]])
    assert overlap == [False]


def test_what_takes_turns():
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT 1 AS x")
    relations = [_remote_source.RelationConnection(r) for r in (con.table("d"), con.sql("SELECT * FROM d"))]
    assert all(_remote_source.in_turn(r) is _remote_source.in_turn(con) for r in relations)
    # Two relations do not share the name that duckdb defines on the connection while it runs a statement.
    assert relations[0].name != relations[1].name
    cursor = con.cursor()
    for own in (cursor, _remote_source.RelationConnection(cursor.table("d"))):
        assert _remote_source.in_turn(own) is not _remote_source.in_turn(con)


@pytest.mark.parametrize("source", ["name", "table"])
def test_reduce_refuses_the_rows_of_another_statement(source, monkeypatch):
    if source == "table":
        pytest.importorskip("pyarrow")  # (DuckDB gives the rows of a relation in batches through it)
    monkeypatch.setattr(_reduce, "_BATCH_ROWS", 2048)
    con = duckdb.connect()
    con.execute("CREATE TABLE d AS SELECT range AS x FROM range(300000)")
    D = design_matrix("x", con, table="d") if source == "name" else design_matrix("x", con.table("d"))

    seen = []

    def f(X):
        if not seen:
            con.execute("SELECT 1.0 AS v0, 2.0 AS v1 FROM range(9)")
        seen.append(len(X))
        return {"n": float(X.shape[0])}

    with pytest.raises((RuntimeError, duckdb.Error), match="Another statement ran|open result"):
        XtX.design_reduce(D, f)


def test_table_of_a_schema():
    con = duckdb.connect()
    con.execute("CREATE SCHEMA s; CREATE TABLE s.d AS SELECT range::DOUBLE AS x FROM range(5)")

    def total(table, formula="~ 0 + x"):
        return model_matrix(formula, con, materializer=XtX.FormulaicMaterializer,
                            materializer_params={"table": table}).crossprod()

    assert total("s.d") == 30
    assert total("memory.s.d") == 30
    assert total("s.d", "~ 0 + .") == 30
    # the table with that whole name comes first
    con.execute('CREATE TABLE "s.d" AS SELECT 1.0 AS x')
    assert total("s.d") == 1
    assert total("s.d", "~ 0 + .") == 1
    with pytest.raises(duckdb.CatalogException):
        total("s.nope")
