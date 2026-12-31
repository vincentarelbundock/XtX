"""Compare repeated and explicitly shared Poisson means, one thread budget per process."""
import os
import sys
from time import perf_counter

threads = int(os.environ["OMP_NUM_THREADS"])
reps = int(os.environ.get("REPS", "16"))
assert threads in (1, 4) and reps > 0
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = str(threads)

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

XtX.options(threads=threads)
print("Python", XtX.__file__, "threads", XtX.options()["threads"], file=sys.stderr)


def repeated(X, b, y):
    eta = X @ b
    return dict(value=np.sum(np.exp(eta) - y * eta), gradient=X.T @ (np.exp(eta) - y),
                hessian=X.T @ (np.exp(eta)[:, None] * X))


def factored(X, b, y):
    eta = X @ b
    mu = np.exp(eta)
    return dict(value=np.sum(mu - y * eta), gradient=X.T @ (mu - y), hessian=X.T @ (mu[:, None] * X))


def block(fn, b):
    with XtX.design_fuse() as out:
        out.output(**fn(X, b, y))
    return dict(out)


rng = np.random.default_rng(33)
n = 200000
d = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.permutation(np.arange(n) % 100))))
X = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
y = rng.poisson(np.exp(0.3 * d.x.to_numpy())).astype(float)
B = rng.normal(size=(reps + 2, X.shape[1])) / 10
calls = dict(prepared_repeated=XtX.design_prepare(repeated, X, fixed={"y": y}),
             prepared_factored=XtX.design_prepare(factored, X, fixed={"y": y}),
             block_repeated=lambda b: block(repeated, b), block_factored=lambda b: block(factored, b))
print("build\tlang\tthreads\tround\tmethod\tcall_ms\tchecksum\tmax_scaled_error")
for i, b in enumerate(B, -1):
    results, times = {}, {}
    for key in reversed(calls) if i % 2 else calls:
        f = calls[key]
        start = perf_counter()
        z = f(b=b)
        times[key] = 1000 * (perf_counter() - start)
        results[key] = z
    ref = factored(X, b, y)
    for key, z in results.items():
        assert list(z) == list(ref)
        err = 0.
        for k, x in z.items():
            assert np.shape(x) == np.shape(ref[k])
            diff = np.max(np.abs(x - ref[k]) / (1 + np.abs(ref[k])))
            assert diff < 1e-9, (i, key, k, diff)
            err = max(err, diff)
        if i > 0:
            print(os.environ.get("BUILD", "local"), "Python", threads, i, key, times[key],
                  sum(np.sum(x**2) for x in z.values()), err, sep="\t")
