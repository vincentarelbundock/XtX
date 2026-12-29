import numpy as np
import pytest

import XtX

stat = XtX.design_statistic


def check_diagnostics(g, h, j):
    assert stat(g, "nested", by=j)
    assert not stat(j, "nested", by=g)
    assert stat(g, "balanced")
    assert stat(g, "balanced", by=h)
    assert not stat(g, "balanced", by=j)
    np.testing.assert_array_equal(stat(g, "counts"), [6] * 4)


def test_local_diagnostics():
    d = XtX.from_array(np.ones((24, 1)))
    i = np.arange(24)
    g, h, j = [XtX.design_groups(d, i % k) for k in (4, 3, 2)]
    check_diagnostics(g, h, j)
    with pytest.raises(ValueError, match="without"):
        stat(g, "counts", by=j)
    with pytest.raises(TypeError, match="grouping"):
        stat(g, "nested")
    with pytest.raises(ValueError, match="weights"):
        stat(g, "balanced", weights=i)


def test_remote_diagnostics():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i AS x, i%4 AS g, i%3 AS h, i%2 AS j, "
                    "NULLIF(i, 1) AS bad FROM range(24) t(i)")
        d = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h, j = [XtX.design_groups(d, k) for k in ("g", "h", "j")]
        start = len(d._log)
        with XtX.design_fuse() as out:
            out.output(full=stat(g, "balanced", by=h), G=g.G, H=h.G)
        assert out["full"] and out["G"] == 4 and out["H"] == 3
        assert stat(g, "components", by=h) == 1
        assert stat(h, "occupied", by=g) == 12
        assert len(d._log) == start + 1
        assert "COUNT(DISTINCT" in d._log[-1]
        check_diagnostics(g, h, j)
        bad = XtX.design_groups(d, "bad")
        with pytest.raises(ValueError, match="missing values"):
            stat(bad, "nested", by=h)
        u = model_matrix("~ x", con.table("d").filter("x > 0"), materializer=XtX.FormulaicMaterializer)
        gu, hu = [XtX.design_groups(u, k) for k in ("g", "h")]
        assert not stat(gu, "balanced", by=hu)
        assert not stat(gu, "balanced")
        with pytest.raises(ValueError, match="another remote design"):
            stat(g, "nested", by=gu)


def check_metadata(g, h):
    assert stat(g, "singletons") == 2
    assert stat(g, "occupied") == 4
    assert stat(g, "min_size") == 1
    assert stat(g, "max_size") == 3
    assert stat(g, "occupied", by=h) == 5
    assert stat(g, "singletons", by=h) == 3
    assert stat(g, "max_size", by=h) == 2
    assert stat(g, "min_size", by=h) == 1
    assert stat(g, "components", by=h) == 2
    assert stat(h, "components", by=g) == 2


def test_local_metadata():
    d = XtX.from_array(np.ones((7, 1)))
    g = XtX.design_groups(d, [1, 1, 1, 2, 3, 3, 4])
    h = XtX.design_groups(d, [1, 1, 2, 2, 3, 3, 3])
    check_metadata(g, h)
    with pytest.raises(TypeError, match="grouping"):
        stat(g, "components")


@pytest.mark.parametrize("backend", ["sqlite", "duckdb"])
def test_remote_metadata(backend):
    from formulaic import model_matrix
    import sqlite3
    from contextlib import closing

    connect = sqlite3.connect if backend == "sqlite" else pytest.importorskip("duckdb").connect
    with closing(connect(":memory:")) as con:
        con.execute("CREATE TABLE d (x REAL, g INTEGER, h INTEGER)")
        con.executemany("INSERT INTO d VALUES (1, ?, ?)", [(1, 1), (1, 1), (1, 2), (2, 2), (3, 3), (3, 3), (4, 3)])
        d = model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        start = len(d._log)
        with XtX.design_fuse() as out:
            out.output(n=stat(g, "singletons"), low=stat(g, "min_size"), high=stat(g, "max_size"))
        assert (out["n"], out["low"], out["high"]) == (2, 1, 3)
        assert len(d._log) == start + 1
        check_metadata(g, h)
        assert len(d._log) == start + 3  # one-way, two-way, compact edges
        assert "DENSE_RANK" in d._log[-1]
        check_metadata(g, h)
        assert len(d._log) == start + 3
        counts = stat(g, "counts")
        counts[:] = 0
        np.testing.assert_array_equal(stat(g, "counts"), [3, 1, 2, 1])
