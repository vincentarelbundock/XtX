"""Set XTX_THREADS before launching Python. One installed build per process."""
import gc
import os
import statistics
from time import perf_counter_ns

threads = int(os.environ["XTX_THREADS"])
if threads not in (1, 4):
    raise ValueError("Set XTX_THREADS to 1 or 4.")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = str(threads)

import numpy as np
import XtX

XtX.options(threads=threads)
assert XtX.options()["threads"] == threads
if os.getenv("XTX_EXPECT"):
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"])


def run(x, g):
    return XtX.design_statistic(x, "sum", by=g).values


rng = np.random.default_rng(11)
n = 1_000_000
A = np.asfortranarray(rng.standard_normal((n, 3)))
X = XtX.from_array(A)
inputs = {"raw": A, "design": X}
for G in (100_000, 64):
    key = rng.permutation(np.arange(n) % G)
    g = XtX.design_groups(X, key)
    ref = np.zeros((G, 3))
    np.add.at(ref, key, A)
    for x in inputs.values():
        got = run(x, g)
        assert got.shape == ref.shape and np.max(np.abs(got - ref)) < 1e-10
    del got
    gc.collect()

    # Alternate the two inputs. Each sample is milliseconds per call.
    ms = {name: [] for name in inputs}
    for i in range(7):
        order = inputs if i % 2 == 0 else reversed(inputs)
        for name in order:
            x = inputs[name]
            start = perf_counter_ns()
            for _ in range(3):
                run(x, g)
            ms[name].append((perf_counter_ns() - start) / 3e6)
    for name in inputs:
        print(threads, G, name, f"{statistics.median(ms[name]):.6f}", flush=True)
