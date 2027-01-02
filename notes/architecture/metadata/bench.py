"""One installed revision per process. Use the same fixtures and operations as bench.R."""
import gc
import os
import statistics
import sys
from time import perf_counter_ns
import tracemalloc

threads = int(sys.argv[1])
rows = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
section = os.getenv("XTX_SECTION", "all")
revision = os.getenv("XTX_REVISION", "unspecified")
if threads not in (1, 4) or rows < 64 or reps < 1 or section not in ("all", "groups", "interaction", "composition"):
    raise ValueError("Expected THREADS (1 or 4), ROWS >= 64, REPS >= 1 and a valid XTX_SECTION.")
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = str(threads)

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

XtX.options(threads=threads)
assert XtX.options()["threads"] == threads
prepared = hasattr(XtX, "design_compile")
print("revision\tlanguage\tthreads\tcase\tn\tp\tgroups\torder\tkey\top\treps\tmedian_ms\tretained_bytes")


def retained_bytes(fn):
    """Bytes released with one result. Keep its caller and shared inputs live."""
    samples = np.empty(2, dtype=np.int64)
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        held = fn()
        gc.collect()
        samples[0] = tracemalloc.get_traced_memory()[0]
        del held
        gc.collect()
        samples[1] = tracemalloc.get_traced_memory()[0]
    finally:
        if not tracing:
            tracemalloc.stop()
    return int(samples[0] - samples[1])


def measure(case, n, p, groups, order="-", key="-"):
    def run(op, fn, retain=False):
        fn()
        gc.collect()
        ms = []
        for _ in range(reps):
            start = perf_counter_ns()
            result = fn()
            ms.append((perf_counter_ns() - start) / 1e6)
            del result
        live = retained_bytes(fn) if retain else "NA"
        print(revision, "Python", threads, case, n, p, groups, order, key, op, reps,
              f"{statistics.median(ms):.6f}", live, sep="\t", flush=True)

    return run


def permutation(i):
    k = (i * 48271) % 2147483647
    return np.argsort((k % 65521) ** 2 + k // 65521, kind="stable")


def gram(X, w):
    return dict(G=X.T @ (w[:, None] * X))


def score(X, w):
    return dict(s=X.T @ w)


def formula(spec, d):
    return model_matrix(spec, d, materializer=XtX.FormulaicMaterializer)


def products(n):
    i = np.arange(1, n + 1, dtype=np.int64)
    f = (permutation(i) % 64).astype(np.int32)
    x = (i * 73 % 257 - 128) / 32
    d = pd.DataFrame(dict(x=x, f=pd.Categorical(f), g=pd.Categorical((i - 1) % 64)))
    w = (i % 13 - 4) / 8
    keep = list(range(1, 64))
    blocks = [dict(names=["one"]), dict(names=["x"], values=[x]),
              dict(names=[f"f{j + 1}" for j in keep], codes=f, positions=keep),
              dict(names=[f"xf{j + 1}" for j in keep], codes=f, positions=keep, values=[x])]
    cases = dict(shared=lambda: formula("~ x * f", d), distinct=lambda: formula("~ x + f + x:g", d),
                 contrast=lambda: formula("~ x * C(f, contr.sum)", d), blocks=lambda: XtX.from_blocks(blocks, n=n))
    for layout, build in cases.items():
        X = build()
        b = np.arange(1, X.shape[1] + 1) / X.shape[1]
        run = measure(layout, n, X.shape[1], 64)
        run("build", build, True)
        run("build_gram", lambda: gram(build(), w))
        run("gram", lambda: gram(X, w))
        run("predict", lambda: X @ b)
        if prepared:
            def compile_gram():
                return XtX.design_compile(gram, coefficients=None, rows="w")

            bind = compile_gram().bind
            run("compile", compile_gram, True)
            run("bind", lambda: bind(X), True)
            run("own", lambda: XtX.design_own(X), True)
            own = XtX.design_own(X)
            run("bind_owned", lambda: bind(own), True)
            step = bind(own)
            np.testing.assert_allclose(step(w=w)["G"], gram(X, w)["G"], rtol=1e-10, atol=1e-10)
            run("prepared_gram", lambda: step(w=w))


def composition(n):
    i = np.arange(1, n + 1, dtype=np.int64)
    d = pd.DataFrame(dict(x=(i * 73 % 257 - 128) / 32, f=pd.Categorical(permutation(i) % 64)))
    X = formula("~ x * f", d)
    extra = np.array([i % 7, i % 5], dtype=float).T

    def stack():
        return XtX.column_stack((X, extra))

    Z = stack()
    assert Z.shape == (n, X.shape[1] + 2)
    b = np.arange(1, Z.shape[1] + 1) / Z.shape[1]
    run = measure("composition", n, Z.shape[1], 64)
    run("stack", stack, True)
    run("stack_predict", lambda: stack() @ b)
    run("predict", lambda: Z @ b)


def grouped(n):
    i = np.arange(1, n + 1, dtype=np.int64)
    M = np.array([(i * 73 % 257 - 128) / 32, i % 7, i % 5]).T
    X = XtX.from_array(M)
    w = (i % 31 + 1) / 32
    base = ((i - 1) // 10).astype(np.int32)
    G = int(base[-1]) + 1
    for order, ids in (("sorted", base), ("shuffled", base[permutation(i)])):
        ref, weighted = np.zeros((G, 3)), np.zeros((G, 3))
        np.add.at(ref, ids, M)
        np.add.at(weighted, ids, M * w[:, None])
        avg = weighted / np.bincount(ids, weights=w)[:, None]
        labels = np.array([f"k{j:08d}" for j in range(1, G + 1)], dtype=object)
        keys = dict(numeric=ids + 1.125, integer=2 * (ids + 1), factor=pd.Categorical(ids + 1), character=labels[ids])
        for kind, key in keys.items():
            column = {"id": key} if kind == "character" else key

            def code():
                return XtX.design_groups(X, column)

            def sum_by(k):
                return XtX.design_statistic(M, "sum", by=k)

            g = code()
            np.testing.assert_array_equal(sum_by(key).to_numpy(), ref)
            np.testing.assert_array_equal(sum_by(g).to_numpy(), ref)
            run = measure("groups", n, 3, G, order, kind)
            run("code", code, kind == "numeric")
            run("sum_raw", lambda: sum_by(key))
            run("sum_recode", lambda: sum_by(code()))
            run("sum_coded", lambda: sum_by(g))
            if kind in ("numeric", "factor"):
                def means(k):
                    return XtX.design_statistic(M, "mean", by=k, weights=w)

                np.testing.assert_array_equal(means(key).to_numpy(), avg)
                np.testing.assert_array_equal(means(g).to_numpy(), avg)
                run("wmean_raw", lambda: means(key))
                run("wmean_coded", lambda: means(g))
            if kind != "numeric":
                continue

            def mean_by():
                return XtX.design_statistic(M, "mean", by=g)

            np.testing.assert_allclose(mean_by().to_numpy(), ref / np.bincount(ids)[:, None],
                                       rtol=4 * np.finfo(float).eps, atol=0)
            np.testing.assert_array_equal(g.T @ X, ref)
            np.testing.assert_array_equal(g.T @ M, ref)
            run("mean_coded", mean_by)
            run("indicator_design", lambda: g.T @ X)
            run("indicator_matrix", lambda: g.T @ M)
            run("var_coded", lambda: XtX.design_statistic(M, "var", by=g))
            run("sd_coded", lambda: XtX.design_statistic(M, "sd", by=g))
            run("broadcast", lambda: g @ avg)
            if prepared:
                run("code_matrix", lambda: XtX.design_groups(M, key), True)
                def compile_score():
                    return XtX.design_compile(score, coefficients=None, rows="w")

                run("compile", compile_score, True)
                bind = compile_score().bind
                run("own", lambda: XtX.design_own(X), True)
                own = XtX.design_own(X)
                run("bind_raw", lambda: bind(own, by=key), True)
                run("bind_coded", lambda: bind(own, by=g), True)
                step = bind(own, by=g)
                np.testing.assert_array_equal(step(w=w)["s"], weighted)
                run("prepared_score", lambda: step(w=w))


if section in ("all", "interaction"):
    products(min(rows, 200000))
if section in ("all", "composition"):
    composition(min(rows, 20000))
if section in ("all", "groups"):
    grouped(rows)
