"""Ordinary wide products. VmHWM is cumulative across cases in this process."""
import gc
import os
import statistics
import sys
from time import perf_counter_ns

threads, reps = map(int, sys.argv[1:])
if threads not in (1, 4) or reps < 1:
    raise ValueError("Expected THREADS (1 or 4) and REPS >= 1.")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = str(threads)

import numpy as np
import XtX

XtX.options(threads=threads)
assert XtX.options()["threads"] == threads
if os.environ.get("XTX_EXPECT"):
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")


def measure(op, fn, expected):
    np.testing.assert_array_equal(fn(), expected)
    gc.collect()
    times = []
    for _ in range(reps):
        start = perf_counter_ns()
        result = fn()
        times.append((perf_counter_ns() - start) / 1e6)
        del result
    with open("/proc/self/status") as status:
        peak = next(line.split()[1] for line in status if line.startswith("VmHWM:"))
    print(op, f"{statistics.median(times):.6f}", peak, sep="\t", flush=True)


def selected_gram():
    S = X[:, J]
    return S.T @ (w[:, None] * S)


# Fill one column at a time to keep temporary fixture storage small.
i = np.arange(20_000)
M = np.empty((len(i), 512), order="F")
Y = np.empty((len(i), 8), order="F")
for j in range(M.shape[1]):
    M[:, j] = ((i * 17 + j * 31 + (i % 13) * (j % 19)) % 101 - 50) / 32
for j in range(Y.shape[1]):
    Y[:, j] = ((i * 13 + j * 17 + (i % 11) * (j % 7)) % 67 - 33) / 16
w = (i % 17 - 8) / 8
J = [511, 0, 257, 47, 257, 3]
b = np.arange(1, 7) / 8
X = XtX.from_array(M)

print("op\tmedian_ms\tpeak_rss_kib")
measure("rhs8", lambda: X.T @ Y, M.T @ Y)
A = M[:, J]
measure("select_gram", selected_gram, A.T @ (w[:, None] * A))
measure("select_rhs", lambda: X[:, J].T @ Y, A.T @ Y)
measure("select_prediction", lambda: X[:, J] @ b, A @ b)
