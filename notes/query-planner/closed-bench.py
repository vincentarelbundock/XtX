"""Pass the previous build's extension as argv[1]. Run from the repository
root with PYTHONPATH=python/tests OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE.
"""
import importlib.util
import sys
import time

import numpy as np
import pandas as pd
import XtX
from _frames import design_matrix

spec = importlib.util.spec_from_file_location('old._core', sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
rng = np.random.default_rng(17)


def compare(n, levels, formula, method):
    df = pd.DataFrame(dict(g=rng.integers(0, levels, n).astype(str), x=rng.normal(size=n), y=rng.normal(size=n)))
    d = design_matrix("~ " + formula, df)
    a = old.Design(n, d.p, [t.core() for t in d._structure.terms])
    b = d._core_design()
    pivot = None
    if method == 'qr':
        u = np.linalg.qr(np.asarray(d), mode='r')
    else:
        gram = d.T @ d
        if method == 'pivot':
            pivot = rng.permutation(d.p).astype(np.intc)
            gram = gram[np.ix_(pivot, pivot)]
        u = np.linalg.cholesky(gram + np.eye(d.p)).T
        if method == 'partial':
            u[0, 1] = 1
    u = np.asfortranarray(u)
    for threads in (1, 4):
        fun = [lambda: old.factor_quad(a, u, pivot, threads), lambda: XtX._core.factor_quad(b, u, pivot, threads)]
        np.testing.assert_allclose(fun[0](), fun[1](), rtol=1e-12)
        times = np.empty((7, 2))
        for i, row in enumerate(times):
            for j in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                fun[j]()
                row[j] = (time.perf_counter() - start) * 1000
        print(formula, method, n, d.p, threads, *np.round(np.median(times, 0), 3), sep=',', flush=True)


print('formula,method,n,p,threads,previous_ms,closed_ms')
for n, k in [(100000, 100), (100000, 16), (2000, 64)]:
    compare(n, k, '0+g+g:x+g:y', 'chol')
    compare(n, k, '(x+y)*g', 'chol')
for method in ['partial', 'pivot', 'qr']:
    compare(30000, 32, '0+g+g:x+g:y', method)
compare(100000, 4, 'x+y', 'chol')
compare(100000, 64, 'g', 'chol')
