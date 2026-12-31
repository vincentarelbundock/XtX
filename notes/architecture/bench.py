"""One case per Linux worker. See bench.sh for arguments and output columns."""
import gc
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from formulaic import model_matrix
import XtX

label, n, reps = sys.argv[1:]
tag = label.removeprefix("smoke-")
n, reps = int(n), int(reps)
threads = int(os.environ["OMP_NUM_THREADS"])
XtX.options(threads=threads)
print("Python", XtX.__file__, label, "threads", XtX.options()["threads"], file=sys.stderr)
rng = np.random.default_rng(33)
dense = tag in ("10", "128", "512")
if dense:
    data = rng.normal(size=(n, int(tag)))
else:
    k = 20 if tag == "small" else 100
    data = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.permutation(np.arange(n) % k))))
    if tag.startswith("fg"):
        data["g"] = pd.Categorical(rng.integers(30, size=n))
    formula = "~ x + f + g" if tag.startswith("fg") else "~ x + f"
start = perf_counter()
X = XtX.from_array(data) if dense else model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
construct = 1000 * (perf_counter() - start)
p = X.shape[1]
b = rng.normal(size=p) / 30
y = rng.integers(2, size=n).astype(float)
methods = os.environ["METHODS"].split()
outputs = os.environ["OUTPUTS"].split()
spec = """eta = project(X, b)
p = expit(eta)
output gradient = transpose(X, y - p)
output hessian = contract(X, p * (1 - p), X)"""
if "prepared" in methods:
    from XtX._prepared import prepare

    start = perf_counter()
    step = prepare(spec, X, fixed={"y": y}, coefficients="b")
    prep = 1000 * (perf_counter() - start)


def dispatch(full):
    mu = expit(X @ b)
    result = dict(gradient=X.T @ (y - mu))
    if full:
        result["hessian"] = X.T @ ((mu * (1 - mu))[:, None] * X)
    return result


def block(full):
    with XtX.design_fuse() as out:
        mu = expit(X @ b)
        out.output(gradient=X.T @ (y - mu))
        if full:
            out.output(hessian=X.T @ ((mu * (1 - mu))[:, None] * X))
    return dict(out)


def prepared(full):
    return step(b=b) if full else step(b=b, outputs="gradient")


# "native" opts into this comparison in both hosts. Python's bound baseline
# calls the existing interpreter entry point directly, not a native callback.
# Compile and bind once, leaving only tile_expr and its result allocation timed.
if "native" in methods:
    from XtX import _core
    from XtX._prepared import _snapshot

    roots, literals, variants = _core.recipe_compile(spec, "b", ("y",))
    assert tuple(name for name, _ in roots) == ("gradient", "hessian")
    matrix, _, _ = _snapshot(X)
    inputs = (y,) + literals
    bound = {}
    for output in outputs:
        mask = 3 if output == "full" else 1
        ops, active, uses_beta, g, h, total = variants[mask - 1]
        args = tuple(inputs[j] for j in active)
        bound[output] = (matrix, b if uses_beta else None, ops, args, g, h, total, threads, True)


calls = dict(dispatch=dispatch, block=block, prepared=prepared)
assert set(outputs) <= {"gradient", "full"} and reps > 0
jobs = [(method, output) for output in outputs for method in methods]
if dense and os.getenv("SKIP_SLOW") == "1" and ("dispatch", "full") in jobs:
    jobs.remove(("dispatch", "full"))
    print("Skipped Python dense dispatch full", label, file=sys.stderr)
    if not jobs:
        sys.exit(0)
times = {job: [] for job in jobs}
results = {}
gc.collect()
for i in range(reps + 1):
    for job in reversed(jobs) if i % 2 else jobs:
        method, output = job
        full = output == "full"
        if method == "native":
            fn, args = _core.tile_expr, bound[output]
        else:
            fn, args = calls[method], (full,)
        start = perf_counter()
        value = fn(*args)
        times[job].append(1000 * (perf_counter() - start))
        if method == "native":
            assert value is not None, job
        if i == 0:
            if method == "native":
                hessian, gradient, _ = value
                assert (hessian is not None) == full
                value = dict(gradient=gradient, hessian=hessian) if full else dict(gradient=gradient)
            results[job] = value
        del value  # Keep releasing the previous result outside the next measurement.

# Whole-process high-water mark before computing the reference.
peak = next(int(s.split()[1]) / 1024 for s in Path("/proc/self/status").read_text().splitlines()
            if s.startswith("VmHWM:"))
A = data if dense else X
mu = expit(A @ b)
ref = dict(gradient=A.T @ (y - mu))
if "full" in outputs:
    # Avoid a dense n by p copy of the factor design.
    scaled = np.sqrt(mu * (1 - mu))[:, None] * A
    ref["hessian"] = scaled.T @ scaled if dense else scaled.crossprod()
versions = "/".join((sys.version.split()[0], XtX.__version__, np.__version__, scipy.__version__))
for job, z in results.items():
    method, output = job
    full = output == "full"
    assert set(z) == (set(ref) if full else {"gradient"})
    error = 0.
    for name, result in z.items():
        assert result.shape == ref[name].shape
        diff = np.abs(result - ref[name]) / (1 + np.abs(ref[name]))
        assert np.max(diff) < 1e-8, (job, name, np.max(diff))
        error = max(error, np.max(diff))
    first, *raw = times[job]
    name = "bound" if method == "native" else method
    print(os.environ["REVISION"], "Python", versions, threads, label, n, p, name, output,
          construct, prep if method == "prepared" else "NA", first, median(raw), min(raw), max(raw), peak,
          np.sum(z["gradient"]**2), np.sum(z["hessian"]**2) if full else "NA", error,
          ",".join(map(str, raw)), sep="\t")
