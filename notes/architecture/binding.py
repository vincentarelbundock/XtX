"""Time the full creation of a callable separately from taking ownership."""
from time import perf_counter

import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.special import expit

import XtX
from XtX._prepared import _own_rows

XtX.options(threads=1)


def logistic(X, b, y):
    mu = expit(X @ b)
    w = mu * (1 - mu)
    return dict(gradient=X.T @ (y - mu), hessian=X.T @ (w[:, None] * X))


def run(n):
    rng = np.random.default_rng(33)
    d = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.permutation(np.arange(n) % 100))))
    X = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
    y = rng.integers(2, size=n).astype(float)
    for i in range(18):
        start = perf_counter()
        bind = _own_rows(X, fixed={"y": y})
        ready = perf_counter()
        step = bind(logistic)
        compiled = perf_counter()
        another = bind(logistic)
        end = perf_counter()
        print("Python", n, i, 1000 * (ready - start), 1000 * (compiled - ready),
              1000 * (end - compiled), sep="\t")
        # Releasing a previous snapshot can free several large arrays.
        if i < 17:
            del step, another, bind
    b = np.zeros(X.shape[1])
    first, second = step(b=b), another(b=b)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


print("host", "n", "iteration", "ownership_ms", "bind_ms", "rebind_ms", sep="\t")
for n in (100, 200000, 5000000):
    run(n)
