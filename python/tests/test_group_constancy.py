import numpy as np
import pytest

import XtX


def test_constancy_follows_only_same_group_and_preserves_missing():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i+1 AS x, i//2 AS g, i%2 AS h FROM range(6) t(i)")
        d = model_matrix("~ 0 + x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, col) for col in ("g", "h")]
        stat = XtX.design_statistic
        with XtX.design_fuse() as out:
            m = g @ stat(d, "mean", by=g)
            b = m * 2 + 1
            same = stat(b, "varying", by=g)
            other = stat(b, "varying", by=h)
            mixed = stat(d - b, "varying", by=g)
            assert "within-group constancy" in out.explain(same, analyze=True)["optimizations"]
            assert "within-group constancy" not in out.explain(other, details=True)["optimizations"]
            assert "within-group constancy" not in out.explain(mixed, details=True)["optimizations"]
            out.output(same=same, other=other, mixed=mixed)
        np.testing.assert_array_equal(out["same"], [False])
        np.testing.assert_array_equal(out["other"], [True])
        np.testing.assert_array_equal(out["mixed"], [True])
        with XtX.design_fuse() as out:
            m = g @ stat(d, "mean", by=g, weights=d.column("x") * 0)
            out.output(v=stat(m, "varying", by=g))
        assert np.isnan(out["v"][0])
