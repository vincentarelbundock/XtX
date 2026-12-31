"""Local Python compiler and evaluator diagnostic. See trace.md for the TSV schema."""
import argparse
import hashlib
import os
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import XtX
from XtX import _core
from XtX._plan import GraphBuilder, decode_rows


def chain(X, b, y):
    a = X @ b - y
    b1 = np.log1p(np.abs(a))
    c = np.sqrt(1 + b1)
    d = np.expm1(c - 1)
    return dict(score=X.T @ (d / (1 + d)))


def diamond(X, b, y):
    a = X @ b
    u = np.exp(a)
    v = y * a
    return dict(loss=np.sum(u - v), score=X.T @ (u - y), gram=X.T @ (u[:, None] * X))


def score(X, b, y):
    return dict(score=X.T @ (np.exp(X @ b) - y))


def repeated(X, b, y):
    e = X @ b - y
    return dict(a=X.T @ e, b1=X.T @ e, c=X.T @ e, d=X.T @ e)


def distinct(X, b, y):
    e = X @ b - y
    return dict(a=X.T @ e, b1=X.T @ (e + 1), c=X.T @ (e + 2), d=X.T @ (e + 3))


def emit(case, method, *, n=0, p=0, layout="-", digest="-", labels=(), nodes=0,
         ops=0, roots=0, trace="-", calls=0, rep=0, order=0, times=("", ""), error="", status="ok"):
    print(os.getenv("BUILD", "local"), args.seed, args.threads, resolved, case, n, p, layout,
          digest, ",".join(labels) or "-", nodes, ops, roots, trace, method, calls, rep, order,
          *times, error, status, sep="\t")


def timed(fn, batch=1):
    cpu = process_time_ns()
    start = perf_counter_ns()
    for _ in range(batch):
        value = fn()
    wall = perf_counter_ns() - start
    return value, (wall / 1e9 / batch, (process_time_ns() - cpu) / 1e9 / batch)


def limits():
    # The chain reuses a single column. The fan returns one sum per successive prefix.
    for case, sizes in (("chain_plan", (1, 16, 64, 126, 127, 998)), ("prefix_plan", (4, 32, 100))):
        for size in sizes:
            g = GraphBuilder()
            x, b, y = g.placeholder(design=True), g.placeholder(), g.placeholder()
            e = g.emit("product", x, b)
            for i in range(size):
                e = g.emit("add", e, y)
                if case == "prefix_plan" or i == size - 1:
                    g.emit("sum", e)
            graph = [v for record in g.records for v in record]
            compile_packet = lambda: _core.plan(graph, g.about)
            try:
                program = decode_rows(compile_packet())
            except ValueError as exc:
                if size < 127 or str(exc) != "Invalid graph":
                    raise
                emit(case, "limit", nodes=len(g.records), status="expected rejection")
                continue
            if size >= 127:
                raise AssertionError(f"Review changed program limits at {size + 2} nodes")
            for rep in range(args.reps):
                _, times = timed(compile_packet, 100)
                emit(case, "plan", nodes=len(g.records), ops=len(program.ops),
                     roots=len(program.results), rep=rep, times=times)


def describe(fun):
    # Capture the actual descriptor at the extension boundary, outside timings.
    with patch.object(_core, "plan", wraps=_core.plan) as record:
        plan = XtX.design_compile(fun, fixed="y")
    if record.call_count != 1:
        raise AssertionError("Expected a single compiled packet")
    graph, types = record.call_args.args
    return plan, lambda: _core.plan(graph, types)


def probe(fn, b):
    trace = []
    run = _core.tile_expr

    def observe(designs, columns, ops, results, *rest):
        out = run(designs, columns, ops, results, *rest)
        kinds = "".join("P" if left == -2 else "S" if left < 0 else "T" if right < 0 else "G"
                        for left, right in results[:, 1:3])
        trace.append(kinds + ("!" if out is None else ""))
        return out

    with patch.object(_core, "tile_expr", observe):
        fn(b)
    return "/".join(trace) or "-"


def data(n, p, layout):
    rng = np.random.default_rng([args.seed, n, p])
    if layout == "factor":
        x = rng.normal(size=n)
        codes = rng.permutation(np.arange(n) % (p - 1))
        X = XtX.from_blocks([dict(names=["x"], values=[x]),
                             dict(names=[f"g{i}" for i in range(p - 1)], codes=codes)], n=n)
        M = np.zeros((n, p), order="F")
        M[:, 0] = x
        M[np.arange(n), codes + 1] = 1
    else:
        M = np.asfortranarray(rng.normal(size=(n, p)))
        X = XtX.from_array(M if layout == "borrowed" else M.copy(order="C"))
    if layout != "factor" and X._owns_storage() != (layout == "owned"):
        raise AssertionError("Dense storage ownership changed")
    y = rng.integers(2, size=n).astype(float)
    B = rng.normal(size=(25, p)) / np.sqrt(4 * p)
    digest = hashlib.sha256(M.T)
    digest.update(y)
    digest.update(B)
    return M, X, y, B, digest.hexdigest()[:16]


def verify(results, expected, labels):
    error = 0.
    if len(results) != len(expected):
        raise AssertionError("Incomplete coefficient sequence")
    for actual, ref in zip(results, expected):
        if tuple(actual) != labels:
            raise AssertionError((tuple(actual), labels))
        for k in labels:
            if np.shape(actual[k]) != np.shape(ref[k]):
                raise AssertionError((k, np.shape(actual[k]), np.shape(ref[k])))
            diff = np.max(np.abs(actual[k] - ref[k]) / (1 + np.abs(ref[k])))
            if not diff < 1e-9:
                raise AssertionError((k, diff))
            error = max(error, diff)
    return error

def measure(fun, inputs, layout, selected=None):
    M, X, y, B, digest = inputs
    n, p = M.shape
    plan, packet = describe(fun)
    fixed = {"y": y}
    step = plan.bind(X, fixed)
    labels = tuple(plan.slots) if selected is None else selected
    preview = XtX.design_explain(step, outputs=selected)
    if tuple(preview["outputs"]) != labels:
        raise AssertionError(preview)
    info = dict(case=fun.__name__, n=n, p=p, layout=layout, digest=digest, labels=labels,
                nodes=max(plan.program.outputs) + 1, ops=len(plan.program.ops),
                roots=len({plan.slots[k] for k in labels}))
    if selected is None:
        for rep in range(args.reps):
            for name, fn, batch in (("plan", packet, 100),
                                    ("compile", lambda: XtX.design_compile(fun, fixed="y"), 3),
                                    ("bind", lambda: plan.bind(X, fixed), 3)):
                _, times = timed(fn, batch)
                emit(**info, method=name, rep=rep, times=times)

    direct = fun if selected is None else score
    reference = [direct(M, b, y) for b in B]

    def loop(evaluator, betas):
        return [evaluator(b=b, outputs=selected) for b in betas]

    def split(b):
        return {name: step(b=b, outputs=name)[name] for name in labels}

    methods = {
        "numpy": lambda bs: [direct(M, b, y) for b in bs],
        "ordinary": lambda bs: [direct(X, b, y) for b in bs],
        "warm": lambda bs: loop(step, bs),
        "bind_loop": lambda bs: loop(plan.bind(X, fixed), bs),
        "prepare_loop": lambda bs: loop(XtX.design_prepare(fun, X, fixed=fixed), bs),
    }
    if len(labels) > 1:
        methods["split"] = lambda bs: [split(b) for b in bs]
    traces = {name: probe(method, B[:1]) for name, method in methods.items()}
    kinds = {"sum": "S", "transpose": "T", "crossprod": "G"}
    wanted = "".join(kinds[preview["reductions"][k]] for k in labels)
    if traces["warm"] != ("T" if fun is repeated else wanted):
        raise AssertionError((preview, traces))
    if "split" in traces and traces["split"] != "/".join(wanted):
        raise AssertionError((preview, traces))
    for calls in (1, 5, 25):
        bs = B[:calls]
        for rep in range(args.reps):
            order = list(methods)
            if rep % 2:
                order.reverse()
            for pos, name in enumerate(order):
                results, times = timed(lambda: methods[name](bs))
                error = verify(results, reference[:calls], labels)
                emit(**info, method=name, trace=traces[name], calls=calls, rep=rep,
                     order=pos, times=times, error=error)
                del results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--rows", "--n", type=int, nargs="+", default=[256, 16385])
    parser.add_argument("--p", type=int, default=16)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--layout", nargs="+", choices=["borrowed", "owned", "factor"],
                        default=["borrowed", "factor"])
    args = parser.parse_args()
    if min(args.reps, args.threads) < 1 or min(*args.rows, args.p) < 2 or args.seed < 0:
        parser.error("use positive counts, n and p >= 2 and a nonnegative seed")
    XtX.options(threads=args.threads)
    resolved = XtX.options()["threads"]
    if os.getenv("XTX_EXPECT") and not _core.__file__.startswith(os.environ["XTX_EXPECT"] + os.sep):
        raise RuntimeError(f"Unexpected extension {_core.__file__}")
    print("XtX", _core.__file__, "threads", resolved, file=sys.stderr)
    print(*"build seed threads resolved case n p layout digest outputs nodes ops roots trace method calls rep order wall_s cpu_s max_scaled_error status".split(), sep="\t")
    limits()
    for height in args.rows:
        for layout in args.layout:
            inputs = data(height, args.p, layout)
            for fun in (chain, diamond, repeated, distinct):
                measure(fun, inputs, layout)
            measure(diamond, inputs, layout, ("score",))
            del inputs
