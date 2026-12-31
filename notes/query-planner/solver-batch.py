"""One-threaded host batching, including packing and splitting."""
import time
from types import SimpleNamespace

import numpy as np
from XtX import _plan

rng = np.random.default_rng(1108)
print("p,columns,apart_ms,batch_ms,relative_change")
for p in [8, 64, 256, 768]:
    for width in (1, 8):
        x = rng.normal(size=(p, p))
        a = x.T @ x + p*np.eye(p)
        rhs = [rng.normal(size=(p, width)) for _ in range(4)]
        rhs[0] = rhs[0][:, 0]
        nodes = [SimpleNamespace(args=(SimpleNamespace(value=a), b)) for b in rhs]

        def separate():
            return [np.linalg.solve(a, b) for b in rhs]

        def batch():
            return _plan.solves(range(4), nodes)

        old, new = separate(), batch()
        change = max(np.linalg.norm(x-y) / np.linalg.norm(x) for x, y in zip(old, new))
        times = np.empty((9, 2))
        for i, row in enumerate(times):
            for j in [i % 2, 1-i % 2]:
                start = time.perf_counter()
                (separate, batch)[j]()
                row[j] = (time.perf_counter()-start)*1e3
        print(p, 1+width*3, *np.round(np.median(times, axis=0), 4), "%.2g" % change, sep=",")
