"""Paired HC1 timings for the 2012 taxi files and local formulars DuckDB adapter.

Run from the repository root. This benchmark overrides the filter only on
fresh benchmark designs, holding the solver, SQL aggregates and data fixed.
"""

from statistics import median
from time import perf_counter

import duckdb
import formulars
import numpy as np
from scipy.linalg import cho_solve

import XtX

XtX.options(threads=1)


def fit(con, original):
    trips = con.read_parquet("cache/dbreg-taxi/nyc-taxi/**/*.parquet", hive_partitioning=True)
    X = formulars.duckdb_design(
        "tip_amount ~ fare_amount + passenger_count + C(month) + vendor_name", trips
    )
    if original:
        X._filter = " AND ".join(
            f"((CAST(s.{name} AS DOUBLE)) IS NOT NULL AND NOT isnan(CAST(s.{name} AS DOUBLE)))"
            for name in ("tip_amount", "fare_amount")
        ) + ' AND s.passenger_count IS NOT NULL AND s."month" IS NOT NULL AND s.vendor_name IS NOT NULL'
    y = X.column("tip_amount")
    cells = XtX.design_cells(X, y=y, yy=y * y)
    A, counts, totals = cells["X"], cells["n"], cells["totals"]
    L = np.linalg.cholesky(A.T @ (counts[:, None] * A))
    beta = np.linalg.solve(L.T, np.linalg.solve(L, A.T @ totals["y"]))
    eta = A @ beta
    rss = totals["yy"] - 2 * eta * totals["y"] + counts * eta**2
    meat = A.T @ (rss[:, None] * A)
    bread = cho_solve((L, True), np.eye(X.p))
    se = np.sqrt(np.diag(bread @ meat @ bread.T) * X.n / (X.n - X.p))
    assert X.n == 178_544_324 and len(X._log) == 1
    return np.concatenate([beta, se])


if __name__ == "__main__":
    samples = {True: [], False: []}
    with duckdb.connect(config={"memory_limit": "256MB", "threads": 4}) as con:
        for i in range(5):
            results = {}
            for original in (True, False) if i % 2 == 0 else (False, True):
                start = perf_counter()
                results[original] = fit(con, original)
                if i:
                    samples[original].append(perf_counter() - start)
            np.testing.assert_allclose(results[True], results[False], rtol=1e-9, atol=1e-11)
    print(f"Original {median(samples[True]):.3f} s, current {median(samples[False]):.3f} s")
