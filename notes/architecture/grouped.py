"""One process per OMP_NUM_THREADS budget. Exclude group coding and dense checks."""
import os
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

threads = int(os.environ["OMP_NUM_THREADS"])
reps = int(os.environ.get("REPS", "16"))
assert threads in (1, 4) and reps > 0
XtX.options(threads=threads)
print("Python", XtX.__file__, "threads", XtX.options()["threads"], file=sys.stderr)

i = np.arange(200000)
key = i % 2000
f = (key + i // 2000) % 100
d = pd.DataFrame(dict(x=np.sin(i * 0.013), f=pd.Categorical(f)))
X = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(X, key)
weights = dict(plain=None, signed=np.cos(i * 0.037))
# Each contiguous block has all groups in order. Keep the dense reference small.
ref = {k: np.zeros((2000, 101)) for k in weights}
contrasts = np.eye(100)[:, 1:]
x = d.x.to_numpy()
for start in range(0, i.size, 2000):
    rows = slice(start, start + 2000)
    M = np.column_stack((np.ones(2000), x[rows], contrasts[f[rows]]))
    ref["plain"] += M
    ref["signed"] += M * weights["signed"][rows, None]

print("build\tlang\tthreads\tround\tweights\tcall_ms\tchecksum\tmax_abs_error")
for r in range(-1, reps + 1):
    for key in reversed(weights) if r % 2 else weights:
        w = weights[key]
        start = perf_counter()
        z = XtX.design_statistic(X, "sum", by=g, weights=w).values
        ms = 1000 * (perf_counter() - start)
        assert z.shape == ref[key].shape
        err = np.max(np.abs(z - ref[key]))
        assert err < 1e-10, (key, err)
        if r > 0:
            print(os.environ.get("BUILD", "local"), "Python", threads, r, key,
                  ms, np.sum(z**2), err, sep="\t")
