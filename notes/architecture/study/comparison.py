"""One isolated Python worker. See compare.py for fixtures and timing."""
import gc
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.special import expit
import XtX


def logistic(X, b, y):
    eta = X @ b
    neg = eta < 0.
    base = (1. - neg) - y
    t = np.exp(-np.abs(eta))
    inv = 1. / (1. + t)
    tail = t * inv
    w = tail * inv
    return dict(value=np.sum(np.log1p(t) + base * eta),
                score=X.T @ (base - (1. - 2. * neg) * tail), gram=X.T @ (w[:, None] * X))


def fit(initial_beta):
    X = build()
    if mode == "prepared":
        step = XtX.design_prepare(logistic, X, fixed={"y": y})

        def evaluate(b, full):
            return step(b=b, outputs=None if full else ("value",))
    else:
        def evaluate(b, full):
            with XtX.design_fuse() as out:
                if full:
                    out.output(**logistic(X, b, y))
                else:
                    eta = X @ b
                    base = (1. - (eta < 0.)) - y
                    out.output(value=np.sum(np.log1p(np.exp(-np.abs(eta))) + base * eta))
            return out

    b = np.zeros(p)
    b[0] = initial_beta
    rejected = 0
    for i in range(41):
        z = evaluate(b, True)
        if not i:
            initial = z
        delta = np.linalg.solve(z["gram"], z["score"])
        if np.max(np.abs(delta)) < 1e-8:
            return b, z["value"], initial, i, rejected
        slope = z["score"] @ delta
        for k in range(31):
            a = 2. ** -k
            trial = b - a * delta
            if evaluate(trial, False)["value"] <= z["value"] * (1 + 2e-15) - 1e-4 * a * slope:
                b = trial
                break
            rejected += 1
        else:
            raise ArithmeticError("Line search failed")
    raise ArithmeticError("No convergence")


def references():
    # Construct the design without Formulaic or XtX, and solve from zero.
    if layout == "continuous":
        M = data
    else:
        x = data.x.to_numpy()
        dummy = (data.f.cat.codes.to_numpy()[:, None] == np.arange(1, len(data.f.cat.categories)))
        parts = (data.b, dummy) if layout == "mixed" else (dummy, x[:, None] * dummy)
        M = np.column_stack((np.ones(n), x, *parts))
    (M @ beta).tofile(folder / "xb")
    b = np.zeros(p)
    b[0] = 3.
    mu = expit(M @ b)
    (M.T @ (mu - y)).tofile(folder / "score0")
    (M.T @ ((mu * (1 - mu))[:, None] * M)).ravel(order="F").tofile(folder / "gram0")
    b.fill(0)
    for _ in range(40):
        mu = expit(M @ b)
        delta = np.linalg.solve(M.T @ ((mu * (1 - mu))[:, None] * M), M.T @ (mu - y))
        b -= delta
        if np.max(np.abs(delta)) < 1e-11:
            loss = np.logaddexp(0, (1 - 2*y) * (M @ b)).sum()
            np.r_[b, loss].tofile(folder / "solution")
            return
    raise ArithmeticError("Dense reference did not converge")


def error(got, ref):
    got = np.asarray(got).ravel(order="F")
    assert got.shape == ref.shape
    gap = np.max(np.abs(got - ref) / (1 + np.abs(ref)))
    if not gap < 2e-8:
        raise ArithmeticError(f"Scaled gap {gap}")
    return gap


mode, reps, *paths = sys.argv[1:]
threads = int(os.environ.get('XTX_PROFILE_THREADS', '4'))
XtX.options(threads=threads)
if not int(reps) and mode != "reference":
    sys.path.insert(0, str(Path(os.environ["XTX_HEAP_R"]).parent))
    from memory import heap_meter
    meter = heap_meter()
assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/") and XtX.options()["threads"] == threads
for path in paths:
    folder = Path(path)
    layout, n, p = folder.name.split("-")
    n, p = int(n), int(p)

    def read(name, dtype=float):
        return np.fromfile(folder / name, dtype=dtype)

    if layout == "continuous":
        data = read("X").reshape((n, p), order="F")
        build = lambda: XtX.from_array(data)
    else:
        data = pd.DataFrame(dict(x=read("x"), b=read("b", np.int32), f=pd.Categorical(read("f", np.int32))))
        formula = "~ x + b + f" if layout == "mixed" else "~ x * f"
        build = lambda: model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
    u, w, beta = read("Y")[:n], read("w"), np.arange(1, p+1) / p
    y = (u > 0).astype(float)
    if mode == "reference":
        references()
        continue
    X = build()
    refs = dict(xb=read("xb"), gram=read("gram"), score=read("rhs")[:p], fit=read("solution"))
    g0, H0 = read("score0"), read("gram0")
    calls = dict(xb=lambda: X @ beta, gram=lambda: X.T @ (w[:, None] * X), score=lambda: X.T @ u,
                 fit=lambda: fit(0.), backtrack=lambda: fit(3.))
    for op, call in calls.items():
        if op == "fit":
            del X
        gc.collect()
        steps = rejects = 0
        if not int(reps):
            call()
            result, peak, allocated = meter(call)
            print(layout, op, peak, allocated, sep="\t")
            del result
            continue
        for rep in range(int(reps) + 1):
            start = perf_counter_ns()
            ans = call()
            ms = (perf_counter_ns() - start) / 1e6
            # Match R's post-exec peak. getrusage can include the launcher.
            rss = int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                           if line.startswith("VmHWM:")))
            if op in ("fit", "backtrack"):
                b, value, first, steps, rejects = ans
                gap = error(np.r_[b, value], refs["fit"])
                if op == "backtrack":
                    gap = max(gap, error(first["score"], g0), error(first["gram"], H0))
            else:
                gap = error(ans, refs[op])
            if rep:
                print(layout, n, p, op, rep, ms, gap, steps, rejects, rss, sep="\t", flush=True)
