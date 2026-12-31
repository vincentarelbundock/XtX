"""Run with one or four OpenMP and BLAS threads. See types.md."""
import ctypes as c
import os
from statistics import median
from time import perf_counter_ns

import numpy as np
import XtX


lib = c.CDLL(os.environ["GRAM_SO"])
lib.pack.argtypes = lib.gram.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p]
lib.pack.restype = c.c_int
lib.gram.restype = None
threads = int(os.environ["OMP_NUM_THREADS"])
XtX.options(threads=threads)
rng = np.random.default_rng(8941)


def bench(n, p, bits, mixed):
    q = p // 2 if mixed else p
    X = np.asfortranarray(rng.integers(1 << bits, size=(n, p)), dtype=float)
    if mixed:
        X[:, q:] = rng.normal(size=(n, p-q))
    D = XtX.from_array(X)
    planes = np.empty(((n+63)//64, q, bits), dtype=np.uint64)

    def packed(repack=False):
        if repack and not lib.pack(X.ctypes.data, n, q, bits, planes.ctypes.data):
            raise ValueError("not in the supported range")
        G = np.empty((q, q), order="F")
        lib.gram(planes.ctypes.data, n, q, bits, G.ctypes.data)
        if not mixed:
            return G
        # Share one product for cross-block and continuous entries.
        H = X.T @ X[:, q:]
        return np.block([[G, H[:q]], [H[:q].T, H[q:]]])

    ref = D.crossprod()
    check = packed(True)
    np.testing.assert_array_equal(ref[:q, :q], check[:q, :q])
    np.testing.assert_allclose(ref, check, atol=1e-9, rtol=1e-11)
    funcs = [D.crossprod, lambda: packed(True), packed]
    times = [[], [], []]
    for r in range(9):
        for i in rng.permutation(3):
            t = perf_counter_ns()
            funcs[i]()
            times[i].append((perf_counter_ns()-t)/1e6)
    print(threads, n, p, bits, int(mixed), *(round(median(x), 4) for x in times), sep=",", flush=True)


for n, p in [(100003, 16), (32003, 128), (4099, 256)]:
    for bits in [1, 2, 4]:
        bench(n, p, bits, False)
    bench(n, p, 1, True)
