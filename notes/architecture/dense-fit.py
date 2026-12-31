"""Paired 20,000 x 128 logistic fits. Launch once per OMP_NUM_THREADS=1 or 4.

python/.venv/bin/python notes/architecture/dense-fit.py [--skip-ordinary] [--reference]
One unreported warmup, then eight paired rounds. Setup starts with the shared
Fortran-order NumPy input. Total includes design wrapping, preparation and
its input snapshot, every Newton step and every backtracking trial.
"""
import argparse
import os
import sys
from time import perf_counter

threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = str(threads)

import numpy as np
import XtX


def logistic(X, b, y):
    eta = X @ b
    negative = eta < 0
    base = (1. - negative) - y
    t = np.exp(-np.abs(eta))
    inv = 1. / (1. + t)
    tail = t * inv
    v = np.log1p(t) + base * eta
    u = base - (1. - 2. * negative) * tail
    w = tail * inv
    return dict(value=np.sum(v), gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


def trial(X, b, y):
    # Same value and gradient as the full function. No Gram on a trial.
    eta = X @ b
    negative = eta < 0
    base = (1. - negative) - y
    t = np.exp(-np.abs(eta))
    tail = t * (1. / (1. + t))
    v = np.log1p(t) + base * eta
    u = base - (1. - 2. * negative) * tail
    return dict(value=np.sum(v), gradient=X.T @ u)


def evaluator(method, M, y):
    X = M if method == "numpy" else XtX.from_array(M)
    if method == "prepared":
        from XtX import design_prepare

        step = design_prepare(logistic, X, fixed={"y": y})
        return lambda b, second: step(b=b, outputs=None if second else ("value", "gradient"))

    def evaluate(b, second):
        fn = logistic if second else trial
        if method == "block":
            with XtX.design_fuse() as out:
                out.output(**fn(X, b, y))
            return dict(out)
        return fn(X, b, y)

    return evaluate


def fit(method, M, y):
    start = perf_counter()
    products = evaluator(method, M, y)
    ready = perf_counter()
    trace = []
    b = np.zeros(M.shape[1])
    b[0] = 3.  # Poor initial intercept exercises backtracking.
    rejected = 0
    for steps in range(30):
        z = products(b, True)
        trace.append((b, z))
        g = z["gradient"]
        if np.max(np.abs(g)) <= 1e-8 * len(y):
            break
        delta = np.linalg.solve(z["hessian"], g)
        slope = g @ delta
        assert slope > 0
        alpha = 1.
        for _ in range(31):
            candidate = b - alpha * delta
            result = products(candidate, False)
            trace.append((candidate, result))
            if result["value"] <= z["value"] - 1e-4 * alpha * slope:
                b = candidate
                break
            rejected += 1
            alpha *= 0.5
        else:
            raise RuntimeError(f"Line search failed for {method}")
    else:
        raise RuntimeError(f"No convergence for {method}")
    end = perf_counter()
    return (1000 * (ready - start), 1000 * (end - start), steps, rejected, trace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ordinary", action="store_true")
    parser.add_argument("--reference", action="store_true", help="omit preparation on a reference build")
    parser.add_argument("--reps", type=int, default=8)
    args = parser.parse_args()
    XtX.options(threads=threads)
    print("Python", XtX.__file__, "threads", XtX.options()["threads"], file=sys.stderr)
    assert threads in (1, 4) and XtX.options()["threads"] == threads and args.reps > 0
    rng = np.random.default_rng(33)
    n, p = 20000, 128
    M = rng.normal(size=(p, n)).T
    M[:, 0] = 1.
    eta = -0.3 + 0.4 * M[:, 1] - 0.6 * M[:, 2]
    y = rng.binomial(1, 1. / (1. + np.exp(-eta))).astype(float)
    methods = ["numpy", "block"]
    if not args.reference:
        methods.append("prepared")
    if not args.skip_ordinary:
        methods.insert(1, "ordinary")
    print("threads", "n", "p", "iteration", "method", "setup_ms", "total_ms", "steps", "rejected",
          "calls", "objective", "max_coef_diff", sep="\t")
    for i in range(args.reps + 1):
        pair = {m: fit(m, M, y) for m in (reversed(methods) if i % 2 else methods)}
        _, _, count, rejects, reference = pair["numpy"]
        assert rejects and len(reference) == 2 * count + rejects + 1
        for method, (setup, total, steps, rejected, trace) in pair.items():
            assert (steps, rejected, len(trace)) == (count, rejects, len(reference)), method
            for (b, result), (expected_b, expected) in zip(trace, reference):
                np.testing.assert_allclose(b, expected_b, rtol=1e-9, atol=1e-10)
                assert result.keys() == expected.keys(), method
                for key in expected:
                    np.testing.assert_allclose(result[key], expected[key], rtol=1e-9, atol=1e-9)
            if i:
                print(threads, n, p, i, method, setup, total, steps, rejected, len(trace),
                      result["value"], np.max(np.abs(b - expected_b)), sep="\t", flush=True)


if __name__ == "__main__":
    main()
