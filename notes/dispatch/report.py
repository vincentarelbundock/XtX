"""Run each cell in a fresh Linux process with matching OMP and BLAS budgets.

python notes/dispatch/report.py main plain f
build: main, pr, current. route: plain, block (references only).
case: f, fg, 128, 512, leverage, gramdiag, db [rows].
"""
import gc
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX
from XtX import _remote
_remote._LOG_SQL = True


def rss(field):
    """MiB resident, including libraries and input construction for VmHWM."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024
    raise RuntimeError(field)


def table_scans(plan):
    if isinstance(plan, list):
        return sum(map(table_scans, plan))
    if not isinstance(plan, dict):
        return 0
    return (plan.get("operator_type", plan.get("type")) == "TABLE_SCAN") + sum(map(table_scans, plan.values()))


build, route, tag = sys.argv[1:4]
current = build == "current"
if build == "pr":
    from XtX._design import quadratic_diagonal
    from XtX._diagonals import gram_diagonal
elif not current:
    from XtX import quadratic_diagonal, gram_diagonal
assert build in ("main", "pr", "current") and route in ("plain", "block")
assert tag in ("f", "fg", "128", "512", "leverage", "gramdiag", "db", "logit")
assert not (current and route == "block")
threads = int(os.environ["OMP_NUM_THREADS"])
XtX.options(threads=threads)
print("XtX", XtX.__file__, "threads", threads, file=sys.stderr)
rng = np.random.default_rng(33)
n = {"logit": 20000, "128": 20000, "512": 4000}.get(tag, 200000)
if tag == "db":
    import duckdb

    n = int(sys.argv[4]) if len(sys.argv) > 4 else 300000
    con = duckdb.connect(config={"threads": threads})
    con.execute("""CREATE TABLE obs AS SELECT sin(i * 0.1) AS x, cos(i * 0.3) AS z,
                   CAST(i % 5 AS VARCHAR) AS f, sin(i * 0.7) AS y, CAST(i % 211 AS INTEGER) AS cl
                   FROM range(?) AS r(i)""", [n])
    X = model_matrix("~ x + z + f", con, materializer=XtX.FormulaicMaterializer,
                     materializer_params={"table": "obs"})
    y = X.column("y")
    cl = X.column("cl") if current else "cl"
else:
    if tag in ("128", "512", "logit"):
        X = XtX.from_array(rng.normal(size=(n, 128 if tag == "logit" else int(tag))))
    else:
        d = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.integers(100, size=n)),
                              g=pd.Categorical(rng.integers(30, size=n))))
        X = model_matrix("~ x + f + g" if tag == "fg" else "~ x + f", d, materializer=XtX.FormulaicMaterializer)
    y = rng.normal(size=n)
    cl = rng.integers(211, size=n)
if tag == "leverage":
    V0 = np.linalg.inv(X.T @ X)


if tag == "logit":
    from scipy.special import expit
    b0 = rng.normal(size=X.shape[1]) / 30
    y = (y > 0).astype(float)


def operation():
    if tag == "logit":
        m = expit(X @ b0)
        return dict(G=X.T @ ((m * (1 - m))[:, None] * X), r=X.T @ (y - m))
    if tag == "leverage":
        return dict(h=((X @ V0) * X).sum(axis=1) if current else quadratic_diagonal(X, V0))
    if tag == "gramdiag":
        return dict(g=(X**2).sum(axis=0) if current else gram_diagonal(X))
    V = np.linalg.inv(X.T @ X)
    b = V @ (X.T @ y)
    e = y - X @ b
    h = ((X @ V) * X).sum(axis=1) if current else quadratic_diagonal(X, V)
    S = XtX.design_statistic(X, "sum", by=cl, weights=e).to_numpy()
    if current:
        hc1 = X.T @ ((e**2)[:, None] * X)
        hc3 = X.T @ (((e / (1 - h))**2)[:, None] * X)
    else:
        # The archived remote transpose cannot multiply two scaled designs.
        # Use the Gram of the scaled design, as in the R report.
        hc1 = (e[:, None] * X).crossprod()
        hc3 = ((e / (1 - h))[:, None] * X).crossprod()
    return dict(b=b, hc1=V @ hc1 @ V, hc3=V @ hc3 @ V, cr0=V @ S.T @ S @ V)


def block():
    with XtX.design_fuse() as out:
        out.output(**operation())
    return dict(out)


run = block if route == "block" else operation
gc.collect()
base = rss("VmRSS")
warm = run()
assert all(np.isfinite(a).all() for a in warm.values())
if tag == "leverage":
    assert abs(warm["h"].sum() - X.shape[1]) < 1e-6
gc.collect()
times = []
for _ in range(7):
    if tag == "db":
        X._log.clear()
    start = perf_counter()
    run()
    times.append(1000 * (perf_counter() - start))
peak = rss("VmHWM")
statements = scans = "NA"
if tag == "db":
    # Replay the last timed call's SQL after measuring peak memory.
    sql = list(X._log)
    statements = len(sql)
    scans = sum(table_scans(json.loads(con.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + q).fetchone()[1]))
                for q in sql)
    con.close()
    assert statements and scans
# Language, build, route, case, threads, rows, median ms, peak MiB, pre-call
# MiB, statements, table scans, squared norm of all outputs for spot checks.
print("Python", build, route, tag, threads, n, statistics.median(times), peak, base, statements, scans,
      sum(float(np.sum(a**2)) for a in warm.values()))
