"""Run once per installed Python build. See quadratic.md for the controls."""

import hashlib
import statistics
import sys
import time
import timeit

import numpy as np
import pandas as pd
from formulaic import ModelSpec
import XtX


def run(label, workers=1, n=400_000):
    XtX.options(threads=workers)
    rng = np.random.default_rng(2001)
    data = pd.DataFrame(dict(
        f=pd.Categorical(rng.integers(16, size=n)),
        g=pd.Categorical(rng.integers(16, size=n)),
        h=pd.Categorical(rng.integers(200, size=n)),
        x=rng.normal(size=n),
        u=pd.Categorical(rng.integers(632, size=n)),
        v=pd.Categorical(rng.integers(632, size=n)),
    ))
    # Same dimensions as u + v, but almost every pair is unique.
    pairs = rng.permutation(np.arange(n) % (632 * 632))
    data["a"] = pd.Categorical(pairs // 632)
    data["b"] = pd.Categorical(pairs % 632)
    for formula in ("h", "f * g", "h + g", "h + x", "u + v", "a + b"):
        spec = ModelSpec.from_spec(formula, output="XtX", materializer=XtX.FormulaicMaterializer)
        D = spec.get_model_matrix(data).__wrapped__
        V = np.eye(D.p) + 0.01

        def evaluate():
            return XtX.quadratic_diagonal(D, V)

        result = evaluate()
        digest = hashlib.sha256(result.tobytes()).hexdigest()
        assert D._threads() == workers
        times = timeit.repeat(evaluate, number=1, repeat=9, timer=time.perf_counter)
        print(f"{label},{workers},{formula},{n},{D.p},{statistics.median(times) * 1000:.3f},{digest}")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
