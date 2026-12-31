"""Compare the installed extension to a direct-solve build supplied as argv[1].
Build the control from the same sources omitting just the call to
xtx_factor_groups inside do_factor_quad. Give each extension its own Design.
Run with PYTHONPATH=python/tests OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE.
"""
import importlib.util
import sys
import time

import numpy as np
import pandas as pd
import XtX
from _frames import design_matrix

spec = importlib.util.spec_from_file_location("direct._core", sys.argv[1])
direct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(direct)
rng = np.random.default_rng(110)
n = 100000
df = pd.DataFrame(dict(g=rng.integers(0, 64, n).astype(str),
                       h=rng.integers(0, 8, n).astype(str), x=rng.normal(size=n)))
print('formula,threads,direct_ms,reuse_ms')
for formula in ['~g', '~g+h', '~x*g']:
    d = design_matrix(formula, df)
    a = direct.Design(n, d.p, [t.core() for t in d._structure.terms])
    b = d._core_design()
    u = np.linalg.cholesky(d.T @ d + np.eye(d.p)).T
    for threads in (1, 4):
        fun = [lambda: direct.factor_quad(a, u, None, threads),
               lambda: XtX._core.factor_quad(b, u, None, threads)]
        np.testing.assert_allclose(fun[0](), fun[1](), rtol=1e-12)
        times = np.empty((9, 2))
        for i, row in enumerate(times):
            for j in (i % 2, 1 - i % 2):
                start = time.perf_counter()
                fun[j]()
                row[j] = (time.perf_counter() - start) * 1000
        print(formula, threads, *np.round(np.median(times, 0), 3), sep=',')
