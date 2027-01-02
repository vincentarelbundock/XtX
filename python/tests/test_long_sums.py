"""Sums of many equal values by level (R: test_long_sums.R).

Added one at a time, the errors all go the same way (2e-12 to 5e-12 relative here).
Every route adds them in two levels. The exact sum of m copies of 0.1 is
m * 0.1, rounded once.
"""

import numpy as np
import pandas as pd
import pytest
import XtX
from _frames import design_matrix

N = 600_000
F = np.arange(N) % 3
H = np.arange(N) // (N // 2)
Y = np.full(N, 0.1)
BY_F, BY_H, BOTH = 0.1 * (N // 3), 0.1 * (N // 2), 0.1 * (N // 6)


@pytest.fixture(scope="module")
def designs():
    d = pd.DataFrame({
        "f": pd.Categorical.from_codes(F, list("abc")),
        "h": pd.Categorical.from_codes(H, list("uv")),
        "x": np.resize([-1.0, 1.0, 2.0, 0.5], N),
        "y": Y,
    })
    return {k: design_matrix(k, d) for k in ("~ f + x", "~ f + h", "~ f", "~ h + x", "~ y")}


@pytest.mark.parametrize("threads", [1, 2])
def test_long_sums(designs, threads):
    D, E, L, S, V = designs.values()
    g = XtX.design_groups(D, F)
    two = 1.0 * D + 1.0 * D
    old = XtX.options(threads=threads)
    try:
        # Unit moments are exact across panels and worker merges.
        np.testing.assert_array_equal(E.sum(axis=0), [N, N // 3, N // 3, N // 2])
        assert E.crossprod()[1, 3] == N // 6
        grouped = XtX.design_statistic(E, "sum", by=H)
        np.testing.assert_array_equal(grouped.values[:, 1], [N // 6, N // 6])
        got = {
            "X'y": ((D.T @ Y)[1], BY_F),
            "X'Y": ((D.T @ np.c_[Y, Y])[1, 1], BY_F),
            "X'y, sorted": ((S.T @ Y)[1], BY_H),
            "X'WX": (D.crossprod(weights=Y)[0, 1], BY_F),
            "X'WX, two factors": (E.crossprod(weights=Y)[1, 3], BOTH),
            "X'WZ": ((L.T @ (Y * S))[1, 1], BOTH),
            "column sums": (D.sum(weights=Y)[1], BY_F),
            "sums by group": (np.asarray(XtX.design_statistic(D, "sum", by=H, weights=Y))[1, 1], BOTH),
            "sums by group, numeric": (np.asarray(XtX.design_statistic(V, "sum", by=F))[1, 1], BY_F),
            "sums of a vector by group": ((g.T @ Y)[1], BY_F),
            "sums of a matrix by group": (np.asarray(g.T @ np.c_[Y, Y])[1, 1], BY_F),
            "diagonal": (XtX.gram_diagonal(D, weights=Y)[1], BY_F),
            "operator": ((XtX.gram_operator(D, weights=Y) @ np.eye(4)[1])[1], BY_F),
            "two designs, X'y": ((two.T @ Y)[1], 2 * BY_F),
            "two designs, X'X": (two.crossprod(weights=Y)[0, 1], 4 * BY_F),
            "two designs, diagonal": (XtX.gram_diagonal(two, weights=Y)[1], 4 * BY_F),
        }
    finally:
        XtX.options(**old)
    wrong = {k: v / e - 1 for k, (v, e) in got.items() if not abs(v / e - 1) < 1e-13}
    assert not wrong
