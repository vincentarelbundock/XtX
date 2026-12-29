"""Run from the repository root with an installed XtX and DuckDB."""
import statistics
import time

import duckdb
import numpy as np
from formulaic import model_matrix
import XtX


def gram(x, groups, n):
    start = len(x._log)
    with XtX.design_fuse() as out:
        z = x
        for _ in range(n):
            for g in groups:
                z = z - g @ XtX.design_statistic(z, "mean", by=g)
        out.output(gram=z.T @ z)
    queries = x._log[start:]
    return out["gram"], len(queries), sum(len(s.encode()) for s in queries)


with duckdb.connect(config={"threads": 4}) as con:
    con.execute("CREATE TABLE d AS SELECT (i//10)::INT AS g, (hash(i)%2000)::INT AS h, "
                "sin(i) AS x, cos(i) AS z FROM range(1000000) t(i)")
    x = model_matrix("~ 0 + x + z", con.table("d"), materializer=XtX.FormulaicMaterializer)
    groups = [XtX.design_groups(x, key) for key in ("g", "h")]
    for n in (2, 6, 12, 20):
        ref, count, size = gram(x, groups, n)
        times = []
        for _ in range(3):
            t = time.perf_counter()
            value, nq, _ = gram(x, groups, n)
            times.append((time.perf_counter() - t) * 1000)
            np.testing.assert_allclose(value, ref, atol=1e-7)
            assert nq == count
        print(n, count, size, round(statistics.median(times), 1), flush=True)
