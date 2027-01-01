"""DuckDB cluster scores from two designs can cancel at both stages (#43)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, duckdb


@pytest.mark.parametrize("threads", [1, 4])
def test_cluster_interaction_and_mixed_product(threads):
    def scores(X, Z, y):
        return dict(s=X.T @ y, t=Z.T @ y)

    def finish(s, t):
        return dict(meat=s.T @ s, mixed=s.T @ t)

    # The b slope in group 1 sums L + 1 - L. Across groups, the first
    # mixed entry sums 1 + L - L. Neither reference relies on BLAS order.
    L = 2.**60
    obs = pd.DataFrame(dict(
        g=[1, 1, 1, 1, 2, 3, 3, 4], f=list("abbbaaab"),
        x=[-1., 1., 1., 1., 1., -1., 1., -1.],
        y=[2., L, 1., -L, 1., 1., 2., 1.],
        z=[-.25, 0., 0., 0., L, -L, 0., .5]))
    s = [[-2., 1.], [1., 0.], [1., 0.], [0., -1.]]
    t = [[-.5], [L], [-L], [.5]]
    old = XtX.options(threads=threads)
    try:
        with duckdb.connect() as con:
            con.execute(f"SET threads = {threads}")
            con.register("obs", obs)
            X = design_matrix("~ 0 + f:x", con, table="obs")
            Z = design_matrix("~ 0 + z", con, table="obs")
            plan = XtX.design_compile(scores, designs=("X", "Z"), coefficients=None, fixed="y")
            args = dict(X={"X": X, "Z": Z}, fixed={"y": "y"}, by="g")
            grouped = plan.bind(**args)
            for names in (("s",), ("t", "s")):
                got = grouped(outputs=names)
                np.testing.assert_array_equal(got["keys"], [1, 2, 3, 4])
                np.testing.assert_array_equal(got["s"], s)
                if "t" in names:
                    np.testing.assert_array_equal(got["t"], t)

            cluster = plan.bind(**args, then=finish)
            meat = cluster(outputs="meat")["meat"]
            mixed = cluster(outputs="mixed")["mixed"]
            start = len(X._log)
            both = cluster(outputs=("mixed", "meat"))
            assert len(X._log) == start + 1
            np.testing.assert_array_equal(both["meat"], meat)
            np.testing.assert_array_equal(both["mixed"], mixed)
            np.testing.assert_array_equal(mixed, [[1.], [-1.]])
            # X'y = 0 and X'X = 4 I, so y is the OLS residual at zero
            # and the unadjusted cluster covariance is meat / 16.
            np.testing.assert_array_equal(meat / 16, [[.375, -.125], [-.125, .125]])
    finally:
        XtX.options(**old)
