"""OMP_NUM_THREADS=4 python/.venv/bin/python notes/architecture/vectors.py"""
import os
from statistics import median
import sys
from time import perf_counter

threads = int(os.environ["OMP_NUM_THREADS"])
assert threads in (1, 4)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = str(threads)

import numpy as np
import XtX

XtX.options(threads=threads)
print("Python", XtX.__file__, "NumPy", np.__version__, "threads", XtX.options()["threads"], file=sys.stderr)


def measure(n, p):
    # Same input stream and column-major layout as vectors.R.
    v = ((np.arange(1, n * p + p + n + 1, dtype=np.float64) + 33) * 65539) % 16777213
    v = ((v * v) % 16777213) / 2**23 - 1
    M = v[:n * p].reshape((n, p), order="F")
    b, u = v[n * p:-n], v[-n:]
    X = XtX.from_array(M)
    batch = 32 if n == 100 else 1
    reps = 32
    ops = {"Xb": (lambda: X @ b, lambda: M @ b),
           "Xtu": (lambda: X.T @ u, lambda: M.T @ u)}
    for op, calls in ops.items():
        times = [[], []]
        results = [None, None]
        for i in range(-1, reps + 1):
            for j in (1, 0) if i % 2 else (0, 1):
                f = calls[j]
                start = perf_counter()
                for _ in range(batch):
                    z = f()
                ms = 1000 * (perf_counter() - start) / batch
                if i > 0:
                    times[j].append(ms)
                results[j] = z
        a, ref = results
        err = np.max(np.abs(a - ref) / (1 + np.abs(ref)))
        assert a.shape == ref.shape and err < 1e-9, (op, err)
        xtx, blas = map(median, times)
        print("Python", threads, n, p, op, reps, batch, xtx, blas, xtx / blas, err, sep="\t")


print("lang\tthreads\tn\tp\tproduct\treps\tbatch\txtx_ms\tblas_ms\tratio\tmax_scaled_error")
for shape in ((100, 10), (200000, 10), (20000, 128), (4000, 512)):
    measure(*shape)
