"""Sparse grouping sets in the remote Gram scan."""

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX

duckdb = pytest.importorskip("duckdb")


def test_sparse_grouping_sets():
    # Unequal level counts put some shared sums outside the first branch.
    rng = np.random.default_rng(49)
    data = pd.DataFrame({f"g{j}": rng.integers(0, 7 - j, 700).astype(str) for j in range(5)})
    for j in range(10):
        data[f"x{j}"] = rng.normal(size=len(data))
    formula = "~ " + " + ".join(data.columns)
    data["w"] = rng.uniform(0.1, 3, len(data))
    data.loc[1, "x2"] = np.nan
    complete = data.dropna()
    local = design_matrix(formula, complete)
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("CREATE TABLE d AS SELECT * FROM data")
        remote = design_matrix(formula, con, table="d")
        for weighted in (False, True):
            actual = remote.crossprod(weights="w" if weighted else None)
            expected = local.crossprod(weights=complete["w"].to_numpy() if weighted else None)
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            assert remote._log[-1].count("UNION ALL BY NAME") == 9

        # design_fuse() sends the same statements, and explain() shows them.
        start = len(remote._log)
        remote.crossprod(), remote.crossprod(weights="w"), remote.sum()
        apart = remote._log[start:]
        with XtX.design_fuse() as out:
            nodes = remote.crossprod(), remote.crossprod(weights="w"), remote.sum()
            out.output(**dict(zip(("gram", "weighted", "sums"), nodes)))
            shown = [s["sql"] for s in out.explain(nodes, details=True)["statements"]]
        assert sorted(remote._log[start + len(apart):]) == sorted(shown) == sorted(apart)
        np.testing.assert_allclose(out["gram"], local.crossprod(), atol=1e-10)
        np.testing.assert_allclose(out["weighted"], expected, atol=1e-10)
        np.testing.assert_allclose(out["sums"], local.sum(), atol=1e-10)

        narrow = design_matrix("~ g0 + g1 + g2 + g3 + g4 + x0", con, table="d")
        narrow.crossprod()
        assert "GROUP BY GROUPING SETS" in narrow._log[-1]
