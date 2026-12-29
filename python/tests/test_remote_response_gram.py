"""Transposed products only need the response columns paired with X."""

import re
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from _frames import design_matrix


def test_wide_response_sqlite():
    # Computing Y'Y would add 2080 sums, exceeding SQLite's usual column limit.
    y = np.arange(256, dtype=float).reshape(4, 64)
    names = [f"y{i}" for i in range(y.shape[1])]
    x = np.array([1., -2., 3., -4.])
    with closing(sqlite3.connect(":memory:")) as con:
        pd.DataFrame(y, columns=names).assign(x=x).to_sql("d", con, index=False)
        D = design_matrix("0 + x", con, table="d")
        np.testing.assert_array_equal(D.T @ names, x[None, :] @ y)
        scans = [q for q in D._log if q.startswith("WITH b AS")]
        assert len(scans) == 1
        assert not re.search(r"__xtx_y\d+ \* __xtx_y", scans[0])


@pytest.mark.parametrize("compress,column", [(False, "x"), (True, "x"), (True, "id")])
def test_transpose_and_full_moments(compress, column):
    duckdb = pytest.importorskip("duckdb")
    d = pd.DataFrame({"x": [2., 2., 3., 3.], "id": [1., 2., 3., 4.], "w": [1., 2., 1., 3.]})
    names = ["x", "id"]
    y = d[names].to_numpy()
    with closing(duckdb.connect()) as con:
        con.register("d", d)
        D = design_matrix(f"0 + {column}", con, table="d", compress=compress)
        for scaled in (False, True):
            S = D.column("w") * D if scaled else D
            x = d[column].to_numpy() * (d.w.to_numpy() if scaled else 1)
            D._log.clear()
            np.testing.assert_array_equal(S.T @ names, x[None, :] @ y)
            scans = [q for q in D._log if q.startswith("WITH b AS")]
            # Distinct id values force a retry of the compressed scan.
            assert len(scans) == (2 if compress and column == "id" else 1)
            assert ("AS MATERIALIZED" in scans[0]) == compress
            assert not any(re.search(r"__xtx_y\d+ \* __xtx_y", q) for q in scans)
        full = D._moments(names, "w", True)
        np.testing.assert_array_equal(full["yty"], y.T @ (d.w.to_numpy()[:, None] * y))
