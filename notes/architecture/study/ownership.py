"""Binding and ownership costs using the same dimensions as ownership.R."""
import gc
import os
from time import perf_counter_ns

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX


def total(X, b):
    return dict(value=np.sum(X @ b))


def squares(X, b):
    z = X @ b
    return dict(ss=np.sum(z * z))


XtX.options(threads=4)
assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"]) and XtX.options()["threads"] == 4
bind, other = XtX.design_compile(total).bind, XtX.design_compile(squares)
rng = np.random.default_rng(3911)
beta = np.arange(1, 129) / 128
for layout, n in (("continuous", 100_000), ("mixed", 100_000), ("large", 5_000_000)):
    if layout == "continuous":
        data = rng.normal(size=(128, n)).T
        X = XtX.from_array(data)
        assert not X._owns_storage()
    else:
        data = pd.DataFrame({
            "x": rng.normal(size=n),
            "b": rng.integers(2, size=n, dtype=np.bool_),
            "f": pd.Categorical.from_codes(rng.integers(126, size=n, dtype=np.int8), range(126)),
        }, copy=False)
        X = model_matrix("~ x + b + f", data, materializer=XtX.FormulaicMaterializer)
        assert X.structured and X._owns_storage()
    assert X.shape == (n, 128)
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
            print(layout, *X.shape, i, *(np.diff([t0, t1, t2, t3, t4]) / 1e6))
        else:
            assert a(b=beta) == b(b=beta) and np.isfinite(second(b=beta)["ss"])
        del a, b, second, owned
    del data, X
