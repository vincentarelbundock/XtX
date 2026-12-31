"""Time the two scalar sigmoid instructions in otherwise identical programs.

The old instruction is a diagnostic control on moderate inputs only. It
cannot serve as a reference for negative predictors near overflow.
"""
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from formulaic import model_matrix

import XtX
from XtX import _core
from XtX._prepared import _compile, _snapshot

XtX.options(threads=1)
rng = np.random.default_rng(33)
n = 200_000
data = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.permutation(np.arange(n) % 100))))
X, _, p = _snapshot(model_matrix("~ x + f", data, materializer=XtX.FormulaicMaterializer))
b = rng.normal(size=p) / 30
y = rng.integers(2, size=n).astype(float)


def logistic(X, b, y):
    mu = expit(X @ b)
    u = y - mu
    w = mu * (1 - mu)
    return dict(gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


_, literals, variants = _compile(logistic, "b", ("y",))
ops, slots, _, g, h, total = variants[-1]
inputs = tuple(((y,) + literals)[i] for i in slots)
# XTX_EXPR_PLOGIS and XTX_EXPR_EXPIT in c/include/xtx_core.h.
old = ops.copy()
assert np.count_nonzero(old[:, 0] == 18) == 1
old[old[:, 0] == 18, 0] = 15
for shift in (0., 2.):
    beta = b.copy()
    beta[0] += shift
    times = [[], []]
    answers = [None, None]
    for i in range(62):
        for j in ((0, 1) if i % 2 else (1, 0)):
            code = (old, ops)[j]
            start = perf_counter()
            result = _core.tile_expr(X, beta, code, inputs, g, h, total, 1, True)
            elapsed = 1000 * (perf_counter() - start)
            assert result is not None
            if i:
                times[j].append(elapsed)
            else:
                answers[j] = result
    for main, candidate in zip(*answers):
        np.testing.assert_allclose(main, candidate, rtol=1e-11, atol=1e-10)
    print("shift", shift, "block opcode ms", median(times[0]), "prepared opcode ms", median(times[1]))
