"""One Python fitting process. The study worker supplies its own CLI and data."""
import gc
import os
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
import fit as study  # Sets XtX and BLAS limits before loading the numerical stack.
import numpy as np
from formulaic import model_matrix
import XtX

args = study.args
assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")
assert XtX.options()["threads"] == args.threads
data, y, a, offset = study.inputs()
if "XTX_WRITE_FIXTURE" in os.environ:
    root = Path(os.environ["XTX_WRITE_FIXTURE"])
    for name, v in dict(x=data.x.to_numpy(), y=y, a=a, offset=offset).items():
        v.tofile(root / name)
    for name in data.columns[1:]:
        data[name].cat.codes.to_numpy(dtype=np.int32).tofile(root / name)


def ordinary(X, y, a, offset):
    active = (a != 0).astype(float)
    y = y * active

    def products(b, second):
        if second:
            return study.logistic(X, b, y, active, a, offset)
        # Match the two selected outputs without constructing a Hessian.
        eta = ((X @ b) + offset) * active
        neg = eta < 0.
        base = (1. - neg) - y
        t = np.exp(-np.abs(eta))
        tail = t * (1. / (1. + t))
        return dict(value=np.sum(a * (np.log1p(t) + base * eta)),
                    gradient=X.T @ (a * (base - (1. - 2. * neg) * tail)))

    return products


def measure():
    formula = "~ x + f" if args.factors == 1 else "~ x + f + g"
    make = ordinary if os.environ["XTX_FIT_MODE"] == "ordinary" else study.evaluator
    start = perf_counter_ns()
    X = model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
    p = X.shape[1]
    built = perf_counter_ns()
    products = make(X, y, a, offset)
    scale = np.sum(a)
    ready = perf_counter_ns()
    trace, _, _ = study.newton(products, p, scale)
    end = perf_counter_ns()
    return (built - start) / 1e6, (ready - built) / 1e6, (end - start) / 1e6, trace


for rep in range(args.reps + 1):
    gc.collect()
    build, setup, total, trace = measure()
    if rep:
        peak = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("VmHWM:"))
        path = "".join(kind[0] for kind, _, _ in trace)
        _, b, z = trace[-1]
        print(rep, build, setup, total, peak, path, z["value"], *b, sep="\t", flush=True)
    if rep == args.reps and "XTX_WRITE_FIXTURE" in os.environ:
        for entry in (trace[0], next(row for row in trace if row[0] == "reject"), trace[-1]):
            study.independent(data, y, a, offset, entry)
    del trace
