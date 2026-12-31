"""One worker per OMP_NUM_THREADS budget. Setup times repeat in each TSV row."""
from copy import deepcopy
import os
import sys
from time import perf_counter

threads = int(os.environ["OMP_NUM_THREADS"])
reps = int(os.environ.get("REPS", "16"))
assert threads in (1, 4) and reps > 0
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = str(threads)

import numpy as np
import XtX
from XtX._prepared import _own_rows

XtX.options(threads=threads)
print("Python", XtX.__file__, "threads", XtX.options()["threads"], file=sys.stderr)


def logistic(X, b, y):
    eta = X @ b
    negative = eta < 0
    base = (1. - negative) - y
    t = np.exp(-np.abs(eta))
    inv = 1. / (1. + t)
    tail = t * inv
    v = np.log1p(t) + base * eta
    u = base - (1. - 2. * negative) * tail
    w = tail * inv
    return dict(value=np.sum(v), gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


# Same deterministic binary fractions and column-major order as selection.R.
n, p = 20000, 128
v = ((np.arange(1, n * p + n + (reps + 2) * p + 1, dtype=float) + 33) * 65539) % 16777213
v = ((v * v) % 16777213) / 2**23 - 1
M = v[:n * p].reshape((n, p), order="F")
X = XtX.from_array(M)
y = (v[n * p:n * p + n] > 0).astype(float)
B = v[n * p + n:].reshape((-1, p)) / 8
start = perf_counter()
bind = _own_rows(X, fixed={"y": y})
ready = perf_counter()
step = bind(logistic)
bound = perf_counter()
select = dict(value="value", gradient="gradient", hessian="hessian", all=None)
print("build\tlang\tthreads\tround\toutputs\tsnapshot_ms\tbind_ms\tcall_ms\tchecksum\tmax_scaled_error")
for i, b in enumerate(B, -1):
    results, times = {}, {}
    for key in reversed(select) if i % 2 else select:
        wanted = select[key]
        start_call = perf_counter()
        z = step(b=b, outputs=wanted)
        times[key] = 1000 * (perf_counter() - start_call)
        results[key] = z
    if i == -1:
        first, saved = results, deepcopy(results)
    ref = logistic(M, b, y)
    for key, z in results.items():
        assert list(z) == (list(ref) if key == "all" else [key])
        err = 0.
        for k, x in z.items():
            assert np.shape(x) == np.shape(ref[k])
            diff = np.max(np.abs(x - ref[k]) / (1 + np.abs(ref[k])))
            assert diff < 1e-9, (i, key, k, diff)
            err = max(err, diff)
        if i > 0:
            print(os.environ.get("BUILD", "local"), "Python", threads, i, key,
                  1000 * (ready - start), 1000 * (bound - ready), times[key],
                  sum(np.sum(x**2) for x in z.values()), err, sep="\t")
for key in first:
    for k, x in first[key].items():
        np.testing.assert_array_equal(x, saved[key][k])
