"""Paired row dots through the branch's existing contraction step."""
import gc
import sys
import statistics
import time
import tracemalloc

import numpy as np
import XtX


def run(a, b, what, plan=False):
    with XtX.design_fuse() as f:
        x, y = f.input(a), f.input(b)
        z = x @ y.T
        out = {"diag": lambda: np.diag(z), "trace": lambda: np.trace(z),
               "both": lambda: (np.diag(z), np.trace(z.T)), "full": lambda: (z, np.diag(z)),
               "offset": lambda: np.diag(z, 1), "sum": lambda: np.sum(z)}[what]()
        if plan:
            return "+".join(name for name, ids in f._plan(f._state(out))[1])
        f.output(result=out)
    return f["result"]


def bench():
    rng = np.random.default_rng(9)
    print("variant,order,n,m,k,mode,plan,median_ms,peak_bytes")
    for order in ("C", "F"):
        for n, m, k in [(8, 8, 8), (32, 40, 4096), (768, 1024, 256), (3000, 3500, 16)]:
            a, b = (np.array(rng.standard_normal((i, k)), order=order) for i in (n, m))
            for what in ("diag", "trace", "both", "full"):
                plan = run(a, b, what, True)
                run(a, b, what)
                times = []
                for _ in range(7):
                    t = time.perf_counter_ns()
                    run(a, b, what)
                    times.append((time.perf_counter_ns() - t)/1e6)
                gc.collect()
                tracemalloc.start()
                run(a, b, what)
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                print(sys.argv[1], order, n, m, k, what, plan, round(statistics.median(times), 4), peak, sep=",")


if __name__ == "__main__":
    bench()
