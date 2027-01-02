"""See weighted.sh. A pilot above CAP_MS is reported once and labelled cold."""
import os
from statistics import median
import sys
from time import perf_counter

import numpy as np
import XtX

threads = int(os.environ["OMP_NUM_THREADS"])
XtX.options(threads=threads)
print("Python", XtX.__file__, "threads", XtX.options()["threads"], file=sys.stderr)
reps = int(os.environ["REPS"])
cap = float(os.environ["CAP_MS"])


def products(X, b, w):
    z = X @ b
    return dict(value=np.sum(z), hessian=X.T @ (w[:, None] * X))


for p in map(int, sys.argv[1:]):
    n = {10: 200000, 128: 20000, 512: 4000}[p]
    M = np.asfortranarray(np.random.default_rng(33).normal(size=(n, p)))
    X = XtX.from_array(M)
    b = np.zeros(p)
    smooth = 0.5 + 0.25 * np.sin(2 * np.pi * np.arange(1, n + 1) / n)
    for kind in ("positive", "signed"):
        w = smooth.copy()
        if kind == "signed":
            w[::2] *= -1
        calls = dict(ordinary=lambda: X.T @ (w[:, None] * X),
                     legacy=lambda: X.crossprod(weights=w),
                     blas=lambda: M.T @ (w[:, None] * M))
        if os.environ["PREPARED"] == "1":
            from XtX import design_prepare

            step = design_prepare(products, X, fixed={"w": w})
            calls["prepared"] = lambda: step(b=b, outputs="hessian")["hessian"]
        ref = M.T @ (w[:, None] * M)
        raw = {key: [] for key in calls}
        results = {}
        for i in range(reps + 1):
            for key in reversed(calls) if i % 2 else calls:
                if i and raw[key][0] > cap:
                    continue
                fn = calls[key]
                start = perf_counter()
                value = fn()
                raw[key].append(1000 * (perf_counter() - start))
                results[key] = value
        for key, z in results.items():
            err = np.max(np.abs(z - ref) / (1 + np.abs(ref)))
            assert z.shape == ref.shape and err < 1e-8, (key, err)
            cold = len(raw[key]) == 1
            times = raw[key] if cold else raw[key][1:]
            print(os.environ["REVISION"], "Python", threads, n, p, kind, key,
                  "cold" if cold else "warm", median(times), np.max(np.abs(z - z.T)), err,
                  ",".join(map(str, times)), sep="\t", flush=True)
