"""Selecting a DuckDB result needs only the live layouts but every row filter."""

import numpy as np
import pytest
from _frames import design_matrix, duckdb

import XtX


def _scores(F, X, y):
    return dict(factor=F.T @ y, score=X.T @ y, total=np.sum(y))


def _products(factor, score):
    return dict(mixed=factor.T @ score, meat=score.T @ score)


def test_selected_outputs_defer_factor_levels_but_keep_alignment():
    old = XtX.options(threads=1)
    try:
        with duckdb.connect() as con:
            con.execute("SET threads = 1")
            con.execute("CREATE TABLE obs AS SELECT * FROM (VALUES "
                        "('a', 2, NULL, 1, 1), ('b', 3, 3, 2, 1), ('a', 1, 1, 4, 2), "
                        "(NULL, NULL, 9, 99, 2)) t(f, x, z, y, g)")
            F = design_matrix("~ 0 + f", con, table="obs")
            X = design_matrix("~ x", con, table="obs")
            Z = design_matrix("~ z", con, table="obs")
            plan = XtX.design_compile(_scores, designs=("F", "X"), coefficients=None, fixed="y")
            step = plan.bind(dict(F=F, X=X), fixed={"y": "y"})
            final = plan.bind(dict(F=F, X=X), fixed={"y": "y"}, by="g", then=_products)
            assert step(outputs="total") == {"total": 7.}
            np.testing.assert_array_equal(step(outputs="score")["score"], [7., 12.])
            groups = np.array([[3., 8.], [4., 4.]])
            np.testing.assert_array_equal(final(outputs="meat")["meat"], groups.T @ groups)
            assert F._pending_levels

            # Both designs keep three rows, but Z skips the first and F the last.
            mismatch = plan.bind(dict(F=F, X=Z), fixed={"y": "y"})
            with pytest.raises(ValueError, match="same rows"):
                mismatch(outputs="score")
            assert F._pending_levels
            np.testing.assert_array_equal(step(outputs="factor")["factor"], [5., 2.])

            # An empty table has no factor levels to discover. Its numeric
            # reductions are still defined on the common empty sample.
            con.execute("CREATE TABLE empty_obs AS SELECT * FROM obs LIMIT 0")
            empty = plan.bind(dict(F=design_matrix("~ 0 + f", con, table="empty_obs"),
                                   X=design_matrix("~ x", con, table="empty_obs")), fixed={"y": "y"})
            out = empty(outputs=("score", "total"))
            np.testing.assert_array_equal(out["score"], [0., 0.])
            assert out["total"] == 0.
    finally:
        XtX.options(**old)
