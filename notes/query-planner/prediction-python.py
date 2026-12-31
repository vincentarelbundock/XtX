"""One-worker smoke comparison. Peak MiB includes Python-traced allocations only.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. An explicit full product
is intentionally omitted for the large case.
"""
import time
import tracemalloc

import numpy as np

import XtX

XtX.options(threads=1)
rng = np.random.default_rng(920)
print("rows mode elapsed_ms traced_peak_MiB max_abs_error")
for n in (3072, 50000):
    x = np.asfortranarray(rng.normal(size=(n, 16)))
    d = XtX.from_array(x)
    v = rng.normal(size=(16, 16))
    expected = np.vecdot(x @ v, x)
    modes = ["diagonal", "explicit"]
    if n == 3072:
        modes.append("full")
    for mode in modes:
        with XtX.design_fuse() as f:
            tracemalloc.start()
            start = time.perf_counter()
            if mode == "explicit":
                a = f.compute(XtX.quadratic_diagonal(d, v))
            else:
                z = d @ v @ d.T
                a = np.diag(f.compute(z)) if mode == "full" else f.compute(np.diag(z))
            ms = 1000 * (time.perf_counter() - start)
            peak = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
            print(n, mode, ms, peak, np.max(np.abs(a - expected)))
            np.testing.assert_allclose(a, expected, atol=1e-12)
