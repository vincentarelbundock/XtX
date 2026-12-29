"""Compare explicit local and DuckDB sparse products. Run with XtX installed."""

from statistics import median
from time import perf_counter

import duckdb
from formulaic import model_matrix
import numpy as np

import XtX


def products(x, w, g, h, local):
    start = len(x._log)
    with XtX.design_fuse() as out:
        n = g.T @ (w * h)
        d = g.T @ w
        b = g.T @ (w * x)
        if local:
            out.output(n=n, d=d, b=b)
        else:
            out.output(s=n.T @ (n / d[:, None]), y=n.T @ (b / d[:, None]))
    if local:
        n, d = out["n"], out["d"][:, None]
        s = n.T @ (n / d)
        y = n.T @ (out["b"] / d)
    else:
        s, y = out["s"], out["y"]
    return s.toarray(), y, len(x._log) - start


def benchmark(degree):
    with duckdb.connect(config={"threads": 4, "memory_limit": "1GB"}) as con:
        con.execute(f"""CREATE TABLE d AS SELECT (i//10)::int AS g,
            (hash(i//10, i%{degree})%200)::int AS h, (1+i%3)::DOUBLE AS w,
            sin(i) AS x FROM range(1000000) t(i)""")
        x = model_matrix("~0+x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        w = x.column("w")
        g, h = [XtX.design_groups(x, k) for k in ("g", "h")]
        assert g.G == 100000 and h.G == 200
        times = {"scipy": [], "sql": []}
        for i in range(4):
            for name in list(times)[::(-1 if i % 2 else 1)]:
                start = perf_counter()
                s, y, n = products(x, w, g, h, name == "scipy")
                ms = 1000 * (perf_counter() - start)
                if not i and name == "scipy":
                    s_ref, y_ref = s, y
                np.testing.assert_allclose(s, s_ref, rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(y, y_ref, rtol=1e-8, atol=1e-8)
                if not i:
                    print(degree, name, n, "statements")
                else:
                    times[name].append(round(ms, 1))
        for name, runs in times.items():
            print(degree, name, runs, "median ms", median(runs))


if __name__ == "__main__":
    for degree in (2, 10):
        benchmark(degree)
