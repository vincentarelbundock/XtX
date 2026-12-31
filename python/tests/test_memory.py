"""Memory of the binding (_core.c): a call gives back what it takes."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix

resource = pytest.importorskip("resource")  # (not on Windows)


def fused(D, w, y, b):
    with XtX.design_fuse() as out:
        r = D @ b - y
        out.output(gradient=D.T @ (w * r), hessian=D.crossprod(weights=w), value=(w * r * r).sum())
    return out


def _calls():
    rng = np.random.default_rng(1)
    n = 3000
    d = pd.DataFrame({"x": rng.normal(size=n), "f": pd.Categorical(rng.integers(0, 150, n)), "g": pd.Categorical(rng.integers(0, 4, n))})
    D = design_matrix("~ x * g + C(g, contr.sum) + f", d)
    w, s, y = rng.uniform(size=n), rng.uniform(size=n), np.asfortranarray(rng.normal(size=(n, 2)))
    b, V = np.asfortranarray(rng.normal(size=(D.p, 2))), np.asfortranarray(np.eye(D.p))
    s_inf = np.where(np.arange(n) == 7, np.inf, s)  # the row kernels
    by = np.arange(n) % 5
    values = rng.normal(size=n)[rng.integers(0, n, n)]  # codes by hashing
    C = design_matrix("~ x * g", d)
    F = design_matrix("~ g", d)
    inputs = [w, s, s_inf, y, b, V] + [x for t in D._core_design().terms for c in t[2] for x in c if isinstance(x, np.ndarray)]
    return inputs, {
        "gram": lambda: D.crossprod(weights=w),
        "xty": lambda: D.T @ y,
        "mult": lambda: D @ b,
        "quad": lambda: XtX._design.quadratic_diagonal(D, V),
        "diagonal": lambda: XtX._diagonals.gram_diagonal(D, weights=w),
        "groups": lambda: XtX.design_statistic(D, "sum", by=by, weights=w),
        "sparse": lambda: (s * D).to_sparse(),
        "dense": lambda: np.asarray(D),
        "rows_gram": lambda: (s_inf * D).crossprod(),
        "difference": lambda: (s * D - D).crossprod(),
        "keys": lambda: XtX.design_statistic(D[:, [0, 1]], "sum", by=values, weights=w),
        "operator": lambda: XtX.gram_operator(C, weights=w, rhs=s).mult(b[: C.p, 0]),
        "graph": lambda: fused(D, w, s, b[:, 0]),
        "compress": lambda: XtX.design_reduce(F, w=w, s=s, compress=True)["sums"],
        "selection": lambda: D[:, [0, 3, 5]].crossprod(weights=w),
    }


INPUTS, CALLS = _calls()


@pytest.mark.parametrize("name", CALLS)
def test_calls_give_back_their_memory(name):
    call = CALLS[name]
    with np.errstate(all="ignore"):
        for _ in range(3):  # caches of the design
            call()
        refs = [sys.getrefcount(x) for x in INPUTS]
        for _ in range(20):
            call()
        assert [sys.getrefcount(x) for x in INPUTS] == refs
        if "asan" in os.environ.get("LD_PRELOAD", ""):
            return  # the sanitizer keeps freed memory for a while
        unit = 1024 if sys.platform != "darwin" else 1
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(300):
            call()
        # 300 calls would keep far more than this if each left its scratch memory or its result
        assert (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * unit < 16 * 2**20
