import numpy as np
import pytest

import XtX


@pytest.mark.parametrize("kind", ["matrix", "vector", "means"])
def test_grouped_gram(kind):
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 7 AS g, sin(i) AS x FROM range(1000) t(i)")
        d = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        x = d.column("x")
        i = np.arange(1000)
        ref = np.zeros((7, 2))
        np.add.at(ref, i % 7, np.column_stack((np.ones(len(i)), np.sin(i))))
        if kind == "vector":
            ref = ref[:, 1]
        elif kind == "means":
            ref /= np.bincount(i % 7)[:, None]
        for return_scores in (True, False):
            start = len(d._log)
            with XtX.design_fuse() as out:
                g = XtX.design_groups(d, "g")
                if kind == "means":
                    result = XtX.design_statistic(d, "mean", by=g)
                    s = result.values
                else:
                    result = s = g.T @ (x if kind == "vector" else d)
                out.output(gram=s.T @ s, G=g.G)
                if return_scores:
                    out.output(scores=result)
            # Returning the scores requires their own grouped result.
            assert len(d._log) == start + (2 if return_scores else 1)
            assert out["G"] == 7
            np.testing.assert_allclose(out["gram"], ref.T @ ref)
            if return_scores:
                np.testing.assert_allclose(out["scores"], ref)
            else:
                assert "COUNT(*) AS n FROM" in d._log[-1]
