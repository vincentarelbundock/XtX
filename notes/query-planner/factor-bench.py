"""From the repository root, run with PYTHONPATH=python/tests OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=4 python/.venv/bin/python notes/query-planner/factor-bench.py.
Pass 'factor' or 'full' in separate processes to measure peak RSS on Linux.
"""
import resource
import statistics
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular

import XtX
from _frames import design_matrix


def memory(method):
    x = np.random.default_rng(84).normal(size=(32, 500000)).T
    r = np.linalg.cholesky(x.T @ x).T
    XtX.options(threads=1)
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    if method == 'factor':
        h = XtX.quadratic_diagonal(x, factor=r)
    elif method == 'full':
        z = solve_triangular(r, x.T, trans='T', check_finite=False)
        h = np.einsum('ij,ij->j', z, z)
    else:
        raise ValueError(method)
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.testing.assert_allclose(h.sum(), x.shape[1])
    print(method, (peak - base) / 1024, 'MiB', elapsed, 'seconds')


def compare(d, x):
    r = np.linalg.cholesky(x.T @ x).T

    def covariance():
        inv = np.linalg.inv(r)
        return XtX.quadratic_diagonal(d, inv @ inv.T)

    def factor():
        return XtX.quadratic_diagonal(d, factor=r)

    for threads in (1, 4):
        XtX.options(threads=threads)
        np.testing.assert_allclose(covariance(), factor(), rtol=1e-10)
        times = [[], []]
        for i in range(7):
            for j in [i % 2, 1 - i % 2]:
                start = time.perf_counter()
                (covariance, factor)[j]()
                times[j].append((time.perf_counter() - start) * 1e3)
        print(*x.shape, threads, *[round(statistics.median(a), 3) for a in times])


if __name__ == '__main__':
    if len(sys.argv) > 1:
        memory(sys.argv[1])
    else:
        rng = np.random.default_rng(951)
        print('rows columns workers covariance_ms factor_ms')
        for n, p in [(1000, 8), (100000, 32), (25000, 128)]:
            x = rng.normal(size=(p, n)).T
            compare(XtX.from_array(x), x)
        n = 100000
        d = design_matrix("~ x*g", pd.DataFrame(dict(x=rng.normal(size=n), g=rng.integers(0, 16, n).astype(str))))
        compare(d, np.asarray(d))
