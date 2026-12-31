"""Compare two public sigmoid formulas in complete prepared steps.

The reciprocal formula is a diagnostic control on moderate inputs only. It
cannot serve as a reference for negative predictors near overflow.
"""
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from formulaic import model_matrix

import XtX

XtX.options(threads=1)
rng = np.random.default_rng(33)
n = 200_000
data = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.permutation(np.arange(n) % 100))))
X = model_matrix("~ x + f", data, materializer=XtX.FormulaicMaterializer)
b = rng.normal(size=X.shape[1]) / 30
y = rng.integers(2, size=n).astype(float)


def logistic(X, b, y):
    mu = expit(X @ b)
    u = y - mu
    w = mu * (1 - mu)
    return dict(gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


def reciprocal(X, b, y):
    eta = X @ b
    mu = 1 / (1 + np.exp(-eta))
    u = y - mu
    w = mu * (1 - mu)
    return dict(gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


steps = [XtX.design_prepare(fn, X, fixed={"y": y}) for fn in (reciprocal, logistic)]
for shift in (0., 2.):
    beta = b.copy()
    beta[0] += shift
    times = [[], []]
    answers = [None, None]
    for i in range(62):
        for j in ((0, 1) if i % 2 else (1, 0)):
            start = perf_counter()
            result = steps[j](b=beta)
            elapsed = 1000 * (perf_counter() - start)
            if i:
                times[j].append(elapsed)
            else:
                answers[j] = result
    for name in ("gradient", "hessian"):
        np.testing.assert_allclose(answers[0][name], answers[1][name], rtol=1e-11, atol=1e-10)
    print("shift", shift, "reciprocal ms", median(times[0]), "expit ms", median(times[1]))
