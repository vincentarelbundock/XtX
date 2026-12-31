"""Time a full weighted logistic fit. See fit.md for isolation and replay."""
import argparse
import gc
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import perf_counter_ns, process_time_ns


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("block", "prepared"), required=True)
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--factors", type=int, choices=(1, 2), default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--blas", type=int, choices=(1, 2, 4))
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--reps", type=int, default=8)
    args = p.parse_args()
    if not 10_000 <= args.n <= 5_000_000 or not 1 <= args.threads <= 4 or args.seed < 0 or args.reps < 1:
        p.error("Use 10000..5000000 rows, 1..4 threads, a nonnegative seed and positive reps.")
    return args


args = arguments()
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = str(args.threads if key == "OMP_NUM_THREADS" else args.blas or args.threads)

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.sparse import csr_matrix
from formulaic import model_matrix
import XtX

XtX.options(threads=args.threads)


def inputs():
    rng = np.random.default_rng(args.seed)
    n = args.n
    x = rng.normal(size=n)
    f = rng.permutation(np.arange(n, dtype=np.int32) % 100).astype(np.int8)
    data = dict(x=x, f=pd.Categorical.from_codes(f, range(100)))
    offset = rng.uniform(-0.25, 0.25, n)
    eta = -0.3 + 0.4 * x + (f + 1) / 200.0 + offset
    if args.factors == 2:
        g = rng.integers(30, size=n, dtype=np.int8)
        data["g"] = pd.Categorical.from_codes(g, range(30))
        eta += (g - 15) / 100.0
    a = rng.choice([0., 0.5, 1., 2., 3.], size=n)
    y = rng.binomial(1, expit(eta)).astype(float)
    offset[a == 0] = 1000.
    return pd.DataFrame(data, copy=False), y, a, offset


def logistic(X, b, y, active, a, offset):
    eta = ((X @ b) + offset) * active
    neg = eta < 0.
    base = (1. - neg) - y
    t = np.exp(-np.abs(eta))
    inv = 1. / (1. + t)
    tail = t * inv
    v = a * (np.log1p(t) + base * eta)
    u = a * (base - (1. - 2. * neg) * tail)
    w = a * (tail * inv)
    return dict(value=np.sum(v), gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


def evaluator(X, y, a, offset):
    active = (a != 0).astype(float)
    y = y * active
    if args.method == "prepared":
        step = XtX.design_prepare(logistic, X, fixed={"y": y, "active": active}, rows=("a", "offset"))

        def evaluate(b, second):
            return step(b=b, a=a, offset=offset, outputs=None if second else ("value", "gradient"))
    else:
        def evaluate(b, second):
            with XtX.design_fuse() as out:
                z = logistic(X, b, y, active, a, offset)
                if not second:
                    del z["hessian"]
                out.output(**z)
            return dict(out)
    return evaluate


def newton(products, p, scale):
    trace = []
    b = np.zeros(p)
    b[0] = 3.
    rejected = 0
    for steps in range(51):
        z = products(b, True)
        trace.append(("full", b, z))
        if np.max(np.abs(z["gradient"])) <= 1e-8 * scale:
            return trace, steps, rejected
        delta = np.linalg.solve(z["hessian"], z["gradient"])
        slope = z["gradient"] @ delta
        if not 0 < slope < np.inf:
            raise ArithmeticError("Invalid Newton direction")
        for k in range(61):
            alpha = 2. ** -k
            trial = b - alpha * delta
            t = products(trial, False)
            accepted = t["value"] <= z["value"] - 1e-4 * alpha * slope
            trace.append(("accept" if accepted else "reject", trial, t))
            if accepted:
                b = trial
                break
            rejected += 1
        else:
            raise ArithmeticError("Line search failed")
    raise ArithmeticError("Newton solver failed to converge")


def fit(data, y, a, offset):
    gc.collect()
    cpu = process_time_ns()
    start = perf_counter_ns()
    formula = "~ x + f" if args.factors == 1 else "~ x + f + g"
    X = model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
    p = X.shape[1]
    built = perf_counter_ns()
    products = evaluator(X, y, a, offset)
    scale = np.sum(a)
    ready = perf_counter_ns()
    trace, steps, rejected = newton(products, p, scale)
    end = perf_counter_ns()
    cpu_ms = (process_time_ns() - cpu) / 1e6
    rss = getrusage(RUSAGE_SELF).ru_maxrss
    if rss >= 3_000_000_000 / 1024:
        raise MemoryError("Process exceeded 3 GB")
    times = [(built - start) / 1e6, (ready - built) / 1e6, (end - built) / 1e6,
             (end - start) / 1e6, cpu_ms, rss]
    return p, steps, rejected, times, trace


def check_array(actual, expected, label):
    v, ref = np.asarray(actual), np.asarray(expected)
    if v.shape != ref.shape or not np.all(np.isfinite(v)) or not np.all(np.isfinite(ref)):
        raise ValueError(f"Invalid shape or nonfinite number in {label}")
    # Allow roundoff in near-zero scores after summing millions of signed terms.
    atol = max(1e-10, 16 * args.n * np.finfo(float).eps) if label != "b" else 1e-10
    np.testing.assert_allclose(v, ref, rtol=1e-9, atol=atol, err_msg=label)
    return float(np.max(np.abs(v - ref)))


def independent(data, y, a, offset, entry):
    """Treatment indicators with level zero omitted. No XtX or Formulaic."""
    kind, b, result = entry
    p = 101 + 29 * (args.factors - 1)
    x = data.x.to_numpy()
    f = data.f.cat.codes.to_numpy()
    if args.factors == 2:
        g = data.g.cat.codes.to_numpy()
    value, score, gram = 0., np.zeros(p), np.zeros((p, p))
    for lo in range(0, len(y), 65536):
        s = slice(lo, lo + 65536)
        rows = np.arange(x[s].size)
        dummy = f[s] != 0
        r = [rows, rows, rows[dummy]]
        c = [np.zeros_like(rows), np.ones_like(rows), 1 + f[s][dummy]]
        if args.factors == 2:
            dummy = g[s] != 0
            r.append(rows[dummy])
            c.append(100 + g[s][dummy].astype(np.int32))
        v = np.ones(sum(map(len, r)))
        v[len(rows):2 * len(rows)] = x[s]
        X = csr_matrix((v, (np.concatenate(r), np.concatenate(c))), shape=(len(rows), p))
        eta = X @ b + offset[s]
        sign = 1. - 2. * y[s]
        value += a[s] @ np.logaddexp(0., sign * eta)
        score += X.T @ (a[s] * sign * expit(sign * eta))
        if kind == "full":
            weights = a[s] * expit(-eta) * expit(eta)
            gram += (X.T @ X.multiply(weights[:, None])).toarray()
    check_array(result["value"], value, "value")
    check_array(result["gradient"], score, "gradient")
    if kind == "full":
        check_array(result["hessian"], gram, "hessian")

def pack(trace, p, steps, rejected):
    if len(trace) != 2 * steps + rejected + 1 or not rejected:
        raise ValueError("Expected a complete backtracking trace including a rejection")
    for kind, b, z in trace:
        shapes = {"value": (), "gradient": (p,)}
        if kind == "full":
            shapes["hessian"] = (p, p)
        if set(z) != set(shapes) or b.shape != (p,):
            raise ValueError("Unexpected outputs")
        for name, shape in shapes.items():
            if np.shape(z[name]) != shape or not np.all(np.isfinite(z[name])):
                raise ValueError(f"Invalid {name} in {kind}")
    return dict(kind=np.array([row[0] for row in trace]),
                b=np.stack([row[1] for row in trace]),
                value=np.array([z["value"] for _, _, z in trace]),
                gradient=np.stack([z["gradient"] for _, _, z in trace]),
                hessian=np.stack([z["hessian"] for k, _, z in trace if k == "full"]))


def main():
    if "XTX_EXPECT" in os.environ:
        assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"]+"/")
    if XtX.options()["threads"] != args.threads:
        raise RuntimeError("Unexpected thread budget")
    if not hasattr(XtX, "design_fuse" if args.method == "block" else "design_prepare"):
        raise RuntimeError("Wrong XtX installation for this method")
    print("Python", sys.version.split()[0], "XtX", XtX.__file__, "NumPy", np.__version__, file=sys.stderr)
    root = Path(__file__).resolve().parents[3] / ".arch" / "study-fit"
    path = root / f"n{args.n}-f{args.factors}-t{args.threads}-s{args.seed}.npz"
    if args.method == "prepared":
        with np.load(path, allow_pickle=False) as saved:
            reference = dict(saved)
    else:
        root.mkdir(parents=True, exist_ok=True)
        reference = None
    data = inputs()
    print("method", "n", "p", "factors", "threads", "seed", "iteration", "design_ms", "setup_ms",
          "fit_ms", "total_ms", "cpu_ms", "peak_rss_kib", "steps", "rejected", "calls", "objective",
          "max_coef_diff", "max_value_diff", "max_gradient_diff", "max_hessian_diff", sep="\t")
    for i in range(args.reps + 1):
        p, steps, rejected, times, trace = fit(*data)
        packet = pack(trace, p, steps, rejected)
        if i == 0:
            for entry in (trace[0], next(row for row in trace if row[0] == "reject"), trace[-1]):
                independent(*data, entry)
        if reference is None:
            reference = packet
            np.savez(path, **reference)
        np.testing.assert_array_equal(packet["kind"], reference["kind"])
        gaps = [check_array(packet[k], reference[k], k) for k in ("b", "value", "gradient", "hessian")]
        print(args.method, args.n, p, args.factors, args.threads, args.seed, i, *times, steps, rejected,
              len(trace), packet["value"][-1], *gaps, sep="\t", flush=True)
        del packet, trace


if __name__ == "__main__":
    main()
