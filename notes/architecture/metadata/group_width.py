"""python group_width.py THREADS REPS dense|treatment|sum, one case per process."""
import gc
import os
import statistics
import sys
from time import perf_counter_ns

threads, reps = map(int, sys.argv[1:3])
case, = sys.argv[3:]
if threads not in (1, 4) or reps < 1 or case not in ("dense", "treatment", "sum"):
    raise ValueError("Expected THREADS (1 or 4), REPS >= 1, and dense, treatment or sum.")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = str(threads)

import numpy as np
import XtX

XtX.options(threads=threads)
assert XtX.options()["threads"] == threads
if os.environ.get("XTX_EXPECT"):
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")


def peak():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))


n, G, L = 100_000, 20_000, 128
p = 2 * L
i = np.arange(n)
key = 1 + i % G
J = [p - 1, 2, p - 1, 1]
if case == "dense":
    M = np.empty((n, p), order="F")
    for j in range(p):
        M[:, j] = ((17 * i + 31 * j) % 521 - 260) / 32
    X = XtX.from_array(M)
else:
    x = ((17 * i) % 101 - 50) / 32
    f = (i + 3 * (i // G)) % L
    mapping = (dict(encoding=np.vstack((np.eye(L - 1), -np.ones(L - 1))))
               if case == "sum" else dict(positions=range(1, L)))
    X = XtX.from_blocks([
        dict(names=["one"]), dict(names=["x"], values=[x]),
        dict(names=[f"f{j}" for j in range(2, L + 1)], codes=f, **mapping),
        dict(names=[f"xf{j}" for j in range(2, L + 1)], codes=f, values=[x], **mapping),
    ], n=n)
g = XtX.design_groups(X, key)
assert X.p == p and g.G == G


def run():
    return XtX.design_statistic(X[:, J], "sum", by=g)


# All three high-water marks include setup. Construct the oracle afterwards.
gc.collect()
before = peak()
got = run()
first = peak()
del got
gc.collect()
ms = []
for r in range(reps):
    t0 = perf_counter_ns()
    got = run()
    ms.append((perf_counter_ns() - t0) / 1e6)
    if r + 1 < reps:
        del got
after = peak()

# Only four dense columns. Small dyadic contributions sum exactly.
if case == "dense":
    A = M[:, J]
else:
    main = (f == 0) * 1.0 - (f == L - 1) if case == "sum" else f == 1
    slope = x * ((f == L - 2) * 1.0 - (f == L - 1) if case == "sum" else f == L - 1)
    A = np.column_stack((slope, main, slope, x))
ref = np.zeros((G, len(J)))
np.add.at(ref, key - 1, A)
np.testing.assert_array_equal(got.index, np.arange(1, G + 1))
np.testing.assert_array_equal(got.values, ref)
print("case\tthreads\treps\tn\tG\tp\tk\tmedian_ms\tbefore_peak_kib\tfirst_peak_kib\tafter_peak_kib")
print(case, threads, reps, n, G, p, len(J), f"{statistics.median(ms):.6f}", before, first, after, sep="\t")
