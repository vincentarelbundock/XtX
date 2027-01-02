import numpy as np
import pytest

import XtX


def test_small_known_groups_within():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i%5 AS g, sin(i) AS x, cos(i) AS y FROM range(500) t(i)")
        d = model_matrix("~0+x+y", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g = XtX.design_groups(d, "g", lazy=True)
        assert g.G == 5
        for shift in (0, 1e12):
            con.execute(f"UPDATE d SET x = x + {shift}")
            start = len(d._log)
            w = d - g @ ((g.T @ d) / g.counts[:, None])
            out = dict(gram=w.T @ w)
            if not shift:
                assert len(d._log) == start + 1
                assert "JOIN" in d._log[-1]
            eager = XtX.design_groups(d, "g")
            w = d - eager @ ((eager.T @ d) / eager.counts[:, None])
            np.testing.assert_allclose(out["gram"], w.T @ w, atol=1e-9)
