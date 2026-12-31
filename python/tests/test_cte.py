"""DuckDB projection liveness across repeated group lookups."""

import numpy as np
import pytest

import XtX


def test_cte_projections_and_shared_lookups():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    def sweep(z, groups):
        for group in groups:
            z = z - group @ ((group.T @ z) / group.counts[:, None])
        return z

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 9 AS g, i % 7 AS h, sin(i) AS x FROM range(500) t(i)")
        d = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, k, lazy=True) for k in ("g", "h")]
        start = len(d._log)
        first = sweep(d, [g])
        last = sweep(first, [h, g, h])
        out = dict(gram=last.T @ first)
        assert len(d._log) == start + 1
        assert "EXCLUDE (" in d._log[-1]
        assert g.G == 9
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]
        a = sweep(d, [g])
        b = sweep(a, [h, g, h])
        np.testing.assert_allclose(out["gram"], b.T @ a, atol=1e-10)

        g = XtX.design_groups(d, "g", lazy=True)
        means = (g.T @ d) / g.counts[:, None]
        lookup = g @ means
        out = dict(gram=lookup.T @ lookup)
        assert d._log[-1].count("LEFT JOIN") == 1
        g = XtX.design_groups(d, "g")
        m = g @ ((g.T @ d) / g.counts[:, None])
        np.testing.assert_allclose(out["gram"], m.T @ m, atol=1e-10)


def test_share_repeated_factor_prediction():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 9 AS g, (i % 50)::VARCHAR AS f, sin(i) AS x FROM range(500) t(i)")
        d = model_matrix("~ 0 + f + x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g = XtX.design_groups(d, "g", lazy=True)
        b = np.arange(d.p)
        start = len(d._log)
        p = d @ b
        m = g @ ((g.T @ p) / g.counts)
        out = dict(gram=(p - m).T @ p)
        assert len(d._log) == start + 1
        assert "WITH " in d._log[-1]
        assert d._log[-1].count("LEFT JOIN") == 2
        assert g.G == 9
        p = d @ b
        m = g @ ((g.T @ p) / g.counts)
        second = dict(gram=m.T @ m)
        assert "WITH " not in d._log[-1]
        g = XtX.design_groups(d, "g")
        p = d @ b
        m = g @ ((g.T @ p) / g.counts)
        np.testing.assert_allclose(out["gram"], (p - m).T @ p)
        np.testing.assert_allclose(second["gram"], m.T @ m)
