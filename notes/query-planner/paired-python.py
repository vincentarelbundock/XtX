"""Projected indexing timings. Run from the root with OPENBLAS_NUM_THREADS=1."""
from statistics import median
from time import perf_counter_ns
import tracemalloc

import numpy as np
import pandas as pd
from formulaic import model_matrix

import XtX

rng = np.random.default_rng(132)
dense = XtX.from_array(np.asfortranarray(rng.normal(size=(128, 2048))))
table = pd.DataFrame({"x": rng.normal(size=12003), "f": pd.Categorical(np.arange(12003) % 128)})
mixed = model_matrix("~x*f", table, materializer=XtX.FormulaicMaterializer)


table = pd.DataFrame({"x": rng.normal(size=100003), "f": pd.Categorical(np.arange(100003) % 512)})
wide = model_matrix("~x*f", table, materializer=XtX.FormulaicMaterializer)


def run(d, key, full=False):
    with XtX.design_fuse() as f:
        g = d.T @ d
        t0 = perf_counter_ns()
        z = g if full else g[key]
        t1 = perf_counter_ns()
        f._plan(f._state(z))
        t2 = perf_counter_ns()
        v = f.compute(z)
        return (v[key] if full else v), (t1-t0)/1e3, (t2-t1)/1e3, (perf_counter_ns()-t2)/1e6


print("threads design indices record_us plan_us compute_ms full_ms peak_MiB full_MiB")
for threads in (1, 4):
    XtX.options(threads=threads)
    for label, d in [("dense", dense), ("mixed", mixed), ("wide", wide)]:
        i = rng.integers(d.p, size=d.p)
        for name, key in [
            ("axis", (slice(None), 1)), ("axes", (slice(None), [1, 3, 6])), ("pairs", (i, i[::-1])), ("lists", (i.tolist(), i[::-1].tolist())),
            ("broadcast", np.ix_(i[:40], i[:40])),
        ]:
            ref = run(d, key, True)[0]
            np.testing.assert_allclose(run(d, key)[0], ref, rtol=1e-10, atol=1e-10)
            samples = [run(d, key, full) for _ in range(5) for full in (False, True)]
            peak = []
            for full in (False, True):
                tracemalloc.start()
                run(d, key, full)
                peak.append(tracemalloc.get_traced_memory()[1]/2**20)
                tracemalloc.stop()
            values = [median(v[j] for v in samples[::2]) for j in (1, 2, 3)]
            print(threads, label, name, *(round(k, 4) for k in [*values, median(v[3] for v in samples[1::2]), *peak]))
