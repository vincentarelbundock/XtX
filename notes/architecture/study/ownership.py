"""Binding and ownership costs using the same dimensions as ownership.R."""
import gc
import os
from time import perf_counter_ns

import numpy as np
import XtX


def total(X, b):
    return dict(value=np.sum(X @ b))


def squares(X, b):
    z = X @ b
    return dict(ss=np.sum(z * z))


XtX.options(threads=4)
assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"]) and XtX.options()["threads"] == 4
bind, other = XtX.design_compile(total).bind, XtX.design_compile(squares)
data = np.random.default_rng(3911).normal(size=(128, 100000)).T
X = XtX.from_array(data)
beta = np.arange(1, 129) / 128
bind(X)
for i in range(10):
    gc.collect()
    t0 = perf_counter_ns()
    a = bind(X)
    t1 = perf_counter_ns()
    owned = XtX.design_own(X)
    t2 = perf_counter_ns()
    b = bind(owned)
    t3 = perf_counter_ns()
    second = other.bind(owned)
    t4 = perf_counter_ns()
    if i:
        print("continuous", *data.shape, i, *(np.diff([t0, t1, t2, t3, t4]) / 1e6))
    else:
        assert a(b=beta) == b(b=beta) and np.isfinite(second(b=beta)["ss"])
    del a, b, second, owned
