# The Python benchmarks run on top of this file, as the R ones run on top of
# setup.R: the same data (200,000 rows, five numeric variables, factors of 10
# and 5 levels, 1,000 clusters), the same model with factors, one thread, and
# the same timings: the median of repeated runs, and for XtX the first call
# of an operation on a freshly built design.
import gc
import os
import statistics
import time

import numpy as np
import pandas as pd
from formulaic import model_matrix

import XtX

XtX.options(threads=1)

# BENCH_SIZE=quick (make bench-py-quick) checks the scripts on fewer rows and
# at most 3 iterations; run.py then saves the results outside results/.
quick = os.environ.get("BENCH_SIZE", "full") == "quick"


def iters(k):
    return min(k, 3) if quick else k


rng = np.random.default_rng(1)
n = 20_000 if quick else 200_000
big = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),
    "cl": rng.integers(1, 1001, n),
})
fo = "y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2"

# Prebuilt matrices: formulaic's dense matrix (as a NumPy array) and the
# design matrix
X = model_matrix(fo, big).rhs.to_numpy(dtype=np.float64)


def design():
    return model_matrix(fo, big, materializer=XtX.FormulaicMaterializer).rhs


DX = design()


def _once(f):
    gc.collect()
    t0 = time.perf_counter()
    f()
    return time.perf_counter() - t0


def median_time(f, iterations=10):
    """The median time of f(), in seconds, after one untimed run."""
    f()
    return statistics.median(_once(f) for _ in range(iters(iterations)))


def first_call(op, make=design, iterations=10):
    """The first call of op(D) on a fresh design (built by make(), outside
    the timer), and a repeated call on the same design: the median times in
    seconds, as first_call() in setup.R."""
    first, repeated = [], []
    for _ in range(iters(iterations)):
        D = make()
        first.append(_once(lambda: op(D)))
        repeated.append(_once(lambda: op(D)))
    return statistics.median(first), statistics.median(repeated)


# The algebra of XtX on a dense matrix, with the same BLAS kernels, so that
# the only difference is the matrix: X'X by dsyrk (one triangle, as
# D.crossprod()) and grouped sums by adding the rows into their groups
# (np.bincount, column by column, as design_statistic()). Both memory orders are handled
# without a copy: formulaic's NumPy output is C-ordered, pandas' F-ordered.
from scipy.linalg import blas


def crossprod_dense(X):
    if X.flags.f_contiguous:
        G = blas.dsyrk(1.0, X, trans=1)
    else:
        G = blas.dsyrk(1.0, X.T, trans=0)
    return np.triu(G) + np.triu(G, 1).T


def gsum_dense(X, g, w=None):
    keys, codes = np.unique(g, return_inverse=True)
    E = X if w is None else w[:, None] * X
    return np.column_stack([np.bincount(codes, weights=E[:, j], minlength=len(keys))
                            for j in range(E.shape[1])])


def close(a, b, tol=1e-8):
    a = np.asarray(a.toarray() if hasattr(a, "toarray") else a, dtype=np.float64).ravel()
    b = np.asarray(b.toarray() if hasattr(b, "toarray") else b, dtype=np.float64).ravel()
    scale = max(1.0, float(np.max(np.abs(b), initial=0)))
    assert a.shape == b.shape and float(np.max(np.abs(a - b), initial=0)) <= tol * scale

