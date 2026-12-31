"""Actual first-read prototype including the queue and solve."""
import time
import duckdb
import numpy as np
from formulaic import model_matrix
import XtX
from XtX import _remote
_remote._LOG_SQL = True
import runpy
logistic_step = runpy.run_path("notes/dispatch/prototypes/pending.py")["logistic_step"]

XtX.options(threads=4)
print(XtX.__file__)
con = duckdb.connect(config={"threads": 4})
for n in (300000, 5000000):
    con.execute(f"""CREATE OR REPLACE TABLE d AS SELECT (i%2)::DOUBLE AS y,
        sin(i) AS x, cos(i) AS z, sin(i/7) AS a, cos(i/3) AS b FROM range({n}) t(i)""")
    X = model_matrix("~x + z + a + b", con, materializer=XtX.FormulaicMaterializer,
                     materializer_params={"table": "d"})
    y = X.column("y")
    beta = np.arange(1, X.shape[1] + 1) / 10

    def step(batch):
        return logistic_step(X.__wrapped__, y, beta, batch)

    def count(batch):
        before = len(X._log)
        ans = step(batch)
        print(n, "merged" if batch else "eager", len(X._log) - before, "statements")
        return ans

    step(False)
    np.testing.assert_allclose(count(False), count(True), atol=1e-10)
    ms = np.zeros((9, 2))
    for i in range(9):
        for j in (0, 1) if i % 2 else (1, 0):
            start = time.perf_counter()
            step(j)
            ms[i, j] = 1000 * (time.perf_counter() - start)
    print(n, "eager merged ms", np.median(ms, axis=0), "MAD", 1.4826*np.median(abs(ms-np.median(ms, axis=0)), axis=0))
con.close()
