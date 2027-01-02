"""Measure one Python method on the shared binary fixture. The driver checks warm results across methods."""

import gc
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.special import expit
from scipy.sparse import csc_matrix, issparse
from scipy.linalg import solve_triangular


def weighted(X, w):
    return dict(gram=X.T @ (w[:, None] * X))


def matrices(X, w):
    return dict(plain=X.T @ X, gram=X.T @ (w[:, None] * X))


def joint(X, w, y):
    return dict(gram=X.T @ (w[:, None] * X), xty=X.T @ y)


def logstep(X, b, outcome):
    mu = expit(X @ b)
    w = mu * (1 - mu)
    return dict(score=X.T @ (outcome - mu), gram=X.T @ (w[:, None] * X))


def qr_coef(X, Y):
    Q, R = np.linalg.qr(X, mode="reduced")
    return solve_triangular(R, Q.T @ Y)


def repeat_operator(X, w, B, XtX):
    if XtX:
        A = XtX.gram_operator(X, weights=w)
        return np.column_stack([A @ b for b in B.T])
    return np.column_stack([X.T @ (w * (X @ b)) for b in B.T])


def glm(X, response, penalty, logistic):
    beta = np.zeros(X.shape[1])
    for _ in range(40):
        eta = X @ beta
        mu = expit(eta) if logistic else np.exp(eta)
        weights = mu * (1 - mu) if logistic else mu
        score = X.T @ (response - mu) - beta
        information = X.T @ (weights[:, None] * X) + penalty
        delta = np.linalg.solve(information, score)
        beta += delta
        if np.max(np.abs(delta)) < 1e-8:
            return beta
    raise ArithmeticError("Penalized fit did not converge in 40 steps")


def grouped(X, op, groups, y, XtX):
    if op == "counts":
        return XtX.design_statistic(groups, "counts") if XtX else np.bincount(groups[0])
    if XtX:
        stat = {"means": "mean", "variance": "var"}.get(op, "sum")
        values = XtX.design_statistic(X, stat, by=groups, weights=y if op == "cluster" else None).values
    else:
        key, count = groups

        def reduce_column(x):
            if op == "cluster":
                return np.bincount(key, weights=x * y)
            sums = np.bincount(key, weights=x)
            if op == "group":
                return sums
            means = sums / count
            if op == "means":
                return means
            return np.bincount(key, weights=(x - means[key])**2) / (count - 1)

        values = np.column_stack([reduce_column(x) for x in X.T])
    return values.T @ values if op == "cluster" else values


def workload(folder, layout, n, p, XtX):
    def read(name, dtype=np.float64):
        return np.fromfile(folder / name, dtype=dtype)

    context = {}
    if layout == "continuous":
        # Formulaic reads a matrix term from the context, with one frame row per observation.
        data = pd.DataFrame(index=pd.RangeIndex(n))
        context["Z"] = read("X").reshape((n, p), order="F")
        formula = "~ 0 + Z"
    else:
        data = pd.DataFrame(dict(x=read("x"), b=read("b", np.int32), f=pd.Categorical(read("f", np.int32))))
        formula = {"mixed": "~ x + b + f", "interaction": "~ x * f"}[layout]
    key, w = read("g", np.int32), read("w")
    Y = read("Y").reshape((n, 8), order="F")
    B = read("B").reshape((p, 8), order="F")
    V = read("V").reshape((p, p), order="F")
    outcome, counts = read("outcome"), read("counts")
    y, b, penalty = Y[:, 0], B[:, 0], np.eye(p)

    def build():
        if XtX:
            return model_matrix(formula, data, context=context, materializer=XtX.FormulaicMaterializer)
        return model_matrix(formula, data, context=context).to_numpy(dtype=np.float64)

    def prepare(op):
        X = build()
        if op in ("group", "means", "variance", "cluster", "counts"):
            if XtX:
                groups = XtX.design_groups(X, key)
            else:
                codes = key.astype(np.intp, copy=False)
                groups = codes, np.bincount(codes) if op in ("means", "variance") else None
            return lambda: grouped(X, op, groups, y, XtX)
        if XtX and op in ("prepared", "both", "joint"):
            fun = {"prepared": weighted, "both": matrices, "joint": joint}[op]
            rows = ("w", "y") if op == "joint" else ("w",)
            step = XtX.design_prepare(fun, X, coefficients=None, rows=rows)
            if op == "joint":
                return lambda: step(w=w, y=y)
            if op == "prepared":
                return lambda: step(w=w)["gram"]
            return lambda: step(w=w)
        if op == "plain":
            return lambda: X.T @ X
        if op in ("gram", "prepared"):
            return lambda: X.T @ (w[:, None] * X)
        if op == "xty":
            return lambda: X.T @ y
        if op == "rhs":
            return lambda: X.T @ Y
        if op == "xb":
            return lambda: X @ b
        if op == "predict":
            return lambda: X @ B
        if op == "quadratic":
            return lambda: XtX.quadratic_diagonal(X, V) if XtX else np.einsum("ij,ij->i", X @ V, X)
        if op == "selected":
            return lambda: X[:, :8].T @ (w[:, None] * X[:, -8:])
        if op == "both":
            return lambda: matrices(X, w)
        if op in ("joint", "separate"):
            return lambda: joint(X, w, y)
        if op == "operator":
            return lambda: XtX.gram_operator(X, weights=w) @ b if XtX else X.T @ (w * (X @ b))
        if op == "ols":
            return lambda: np.linalg.solve(X.T @ X, X.T @ y)
        if op == "ridge":
            return lambda: np.linalg.solve(X.T @ X + penalty, X.T @ y)
        if op == "logistic":
            return lambda: glm(X, outcome, penalty, True)
        if op == "poisson":
            return lambda: glm(X, counts, penalty, False)
        if op == "qr":
            if XtX:
                return lambda: XtX.qr(X).coef(Y[:, :4])
            return lambda: qr_coef(X, Y[:, :4])
        if op == "center":
            if XtX:
                return lambda: XtX.design_sweep(X, X.mean())
            return lambda: X - X.mean(axis=0)
        if op == "dense":
            return lambda: np.asarray(X)
        if op == "sparse":
            return lambda: X.to_sparse("csc") if XtX else csc_matrix(X)
        if op == "diagonal":
            if XtX:
                return lambda: XtX.gram_operator(X, weights=w).diagonal
            return lambda: np.sum(X * (w[:, None] * X), axis=0)
        if op == "repeatop":
            return lambda: repeat_operator(X, w, B, XtX)
        if op == "logstep":
            if XtX:
                step = XtX.design_prepare(logstep, X, fixed={"outcome": outcome})
                return lambda: step(b=b)
            return lambda: logstep(X, b, outcome)
        raise ValueError(f"Unknown operation {op}")

    return prepare


def flatten(result):
    if issparse(result):
        result = result.toarray()
    parts = result.values() if isinstance(result, dict) else (result,)
    arrays = [np.asarray(a, dtype=np.float64).ravel(order="F") for a in parts]
    return arrays[0] if len(arrays) == 1 else np.concatenate(arrays)


def measure(folder, mode, op, call, reps, meter):
    start = perf_counter_ns()
    warm = call()
    pilot = perf_counter_ns() - start
    if meter is not None:
        del warm
        result, peak, allocated = meter(call)
        print(mode, op, peak, allocated, sep="\t", flush=True)
        return
    expected = flatten(warm)
    del warm
    if not np.isfinite(expected).all():
        raise ArithmeticError(f"Nonfinite {mode} {op} result")
    expected.tofile(folder / f"check-{mode}-{op}")
    del expected
    batch = min(512, max(1, int(np.ceil(3_000_000 / max(pilot, 1)))))
    for rep in range(1, reps + 1):
        start = perf_counter_ns()
        for _ in range(batch):
            call()
        elapsed = perf_counter_ns() - start
        print(mode, op, rep, batch, elapsed / batch / 1e6, sep="\t", flush=True)


def main():
    folder, layout, n, p, threads, reps, method, mode, ops = sys.argv[1:]
    folder = Path(folder)
    n, p, threads, reps = map(int, (n, p, threads, reps))
    if method == "xtx-python":
        import XtX
        XtX.options(threads=threads)
        if XtX.options()["threads"] != threads:
            raise RuntimeError("XtX cannot provide the requested thread count")
    elif method == "numpy":
        XtX = None
    else:
        raise ValueError(f"Unknown method {method}")
    modes = ("ready", "build") if mode == "both" else (mode,)
    if not (n > p >= 16 and threads >= 1 and reps >= 0 and set(modes) <= {"ready", "build"}):
        raise ValueError("Invalid panel dimensions, thread count, repetitions or mode")
    meter = None
    if reps == 0:
        from memory import heap_meter
        meter = heap_meter()
    prepare = workload(folder, layout, n, p, XtX)
    for kind in modes:
        gc.collect()
        for op in ops.split(","):
            call = prepare(op) if kind == "ready" else lambda op=op: prepare(op)()
            measure(folder, kind, op, call, reps, meter)
            del call


if __name__ == "__main__":
    main()
