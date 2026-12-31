"""Run with one BLAS worker. Traced peaks exclude native scratch and the input."""
import time
import tracemalloc

import numpy as np
import XtX

XtX.options(threads=1)
for n, p in [(50, 3072), (50000, 32), (5000, 512)]:
    x = np.asfortranarray(np.random.default_rng(5).normal(size=(n, p)))
    results = []
    for full in [False, True]:
        d = XtX.from_array(x)
        with XtX.design_fuse() as f:
            g = d.T @ d
            tracemalloc.start()
            t = time.perf_counter()
            a = f.compute(g)[:, 2] if full else f.compute(g[:, 2])
            print(n, p, "full" if full else "column", round((time.perf_counter()-t)*1000, 2),
                  round(tracemalloc.get_traced_memory()[1]/2**20, 2))
            tracemalloc.stop()
            results.append(a.copy())
    np.testing.assert_allclose(*results, atol=1e-10)
