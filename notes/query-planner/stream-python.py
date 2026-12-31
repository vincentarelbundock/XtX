"""Compare a private and an explicitly returned D @ V inside design_fuse.

Run with OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE. Traced peaks exclude
native scratch and the design and coefficient inputs. Write CSV to stdout.
"""
import csv
import sys
import time
import tracemalloc
from statistics import median

import numpy as np
import pandas as pd
from formulaic import model_matrix

import XtX


def execute(d, v, private, check=False):
    with XtX.design_fuse() as f:
        left = d @ v
        diagonal = np.diag(left @ d.T)
        results = [diagonal] if private else [diagonal, left]
        if check:
            _, steps = f._plan(f._state(results))
            assert ("stream" if private else "contraction") in dict(steps)
        return f.compute(results)[0]


def compare(d, v, threads):
    XtX.options(threads=threads)
    stored, streamed = (execute(d, v, mode, check=True) for mode in (False, True))
    np.testing.assert_allclose(streamed, stored, atol=1e-11)
    times = [[], []]
    for trial in range(8):
        for private in ((False, True) if trial % 2 == 0 else (True, False)):
            start = time.perf_counter()
            execute(d, v, private)
            times[private].append(1000 * (time.perf_counter() - start))
    peaks = []
    for private in (False, True):
        tracemalloc.start()
        execute(d, v, private)
        peaks.append(tracemalloc.get_traced_memory()[1] / 2**20)
        tracemalloc.stop()
    return [*(round(median(values), 3) for values in times),
            *(round(peak, 3) for peak in peaks), np.max(np.abs(streamed - stored))]


rng = np.random.default_rng(111)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("design n p threads stored_ms stream_ms stored_mib stream_mib max_abs_diff".split())
for n, p in ((4096, 16), (120000, 16), (70003, 96), (4000, 512)):
    x = rng.normal(size=(p, n)).T
    df = pd.DataFrame(dict(x=x[:, 1], g=pd.Categorical(np.arange(n) % ((p-2)//2)),
                           i=rng.integers(0, 4, n), b=rng.random(n) > .5))
    mixed = model_matrix("~ x*g + i + b", df, materializer=XtX.FormulaicMaterializer)
    v = rng.normal(size=(p, p))
    for name, design in (("dense", XtX.from_array(x)), ("mixed", mixed)):
        assert design.shape == (n, p)
        for count in (1, 4):
            writer.writerow([name, n, p, count, *compare(design, v, count)])
