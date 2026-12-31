"""Small in-memory probe, same environment as factor-bench.py. One BLAS and XtX worker.
Assumes complete codes, scalar numeric components, finite well-scaled data and
small Cartesian products of levels. Do not allocate these tables unconditionally in production.
"""
import math
import time
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from _frames import design_matrix
import XtX


def grouped(d, upper):
    # A row in cell g is a sum of numeric monomials times fixed basis rows B[g].
    # Discover the basis using existing term metadata, including repeated variables.
    factors, numeric, terms = {}, {(): None}, []
    for term in d._structure.terms:
        key = tuple(c.var for c in term.components if c.kind == "n")
        if key not in numeric:
            v = None
            for c in term.components:
                if c.kind == "n":
                    assert c.values.shape[1] == 1
                    v = c.values[:, 0] if v is None else v * c.values[:, 0]
            numeric[key] = v
        for c in term.components:
            if c.kind == "f":
                factors[c.var] = c
        terms.append((term, list(numeric).index(key)))
    sizes = [len(c.levels) for c in factors.values()]
    cells, width = math.prod(sizes), len(numeric)
    codes = np.zeros(d.n, dtype=np.int64)
    levels = {}
    stride = cells
    for c, size in zip(factors.values(), sizes):
        codes *= size
        codes += c.codes - 1
        stride //= size
        levels[c.var] = np.arange(cells) // stride % size
    b = np.zeros((cells, width, d.p))
    for term, j in terms:
        table = np.ones((cells, 1))
        for c in term.components:
            if c.kind == "f":
                block = c.dense_contrast()[levels[c.var]]
                table = (block[:, :, None] * table[:, None, :]).reshape(cells, -1)
        b[:, j, term.off:term.off+term.count] = table
    z = solve_triangular(upper, b.reshape(-1, d.p).T, trans="T", check_finite=False)
    # Orthogonal transformations preserve norms. Cache a small triangular factor
    # per cell, retaining a sum of squares even under severe cancellation.
    r = np.linalg.qr(z.T.reshape(b.shape).transpose(0, 2, 1), mode="r")
    out = np.zeros(d.n)
    for i in range(r.shape[1]):
        val = 0.
        for j, v in enumerate(numeric.values()):
            if j >= i:
                a = r[codes, i, j]
                val = val + (a if v is None else a * v)
        out += val * val
    return out


if __name__ == "__main__":
    XtX.options(threads=1)
    rng = np.random.default_rng(58)
    print("rows levels formula columns covariance_ms factor_ms grouped_ms")
    for n, k in [(100000, 16), (100000, 64), (2000, 64)]:
        df = pd.DataFrame(dict(g=rng.integers(0, k, n).astype(str), x=rng.normal(size=n),
                               h=rng.integers(0, 8, n).astype(str), y=rng.normal(size=n)))
        for f in ["g", "x*g", "(x+y)*g", "x*g+h"]:
            d = design_matrix("~ " + f, df)
            r = np.linalg.cholesky(d.T @ d).T

            def covariance():
                inv = np.linalg.inv(r)
                return XtX.quadratic_diagonal(d, inv @ inv.T)

            funcs = [covariance, lambda: XtX.quadratic_diagonal(d, factor=r), lambda: grouped(d, r)]
            for fun in funcs[1:]:
                np.testing.assert_allclose(fun(), covariance(), rtol=1e-9)
            times = np.empty((5, 3))
            for row in times:
                for j in rng.permutation(3):
                    start = time.perf_counter()
                    funcs[j]()
                    row[j] = (time.perf_counter() - start) * 1000
            print(n, k, f, d.p, *np.round(np.median(times, axis=0), 3), flush=True)
