"""Warm local products. Run from the worktree root, for example:
python/.venv/bin/python notes/architecture/verification/products.py main freezeA --reps 7 --rounds 2

Each worker validates a warm call against dyadic dense arithmetic before timing.
For quadratic diagonals the reference covers 513 rows spanning the full input.
All timings include every row. Raw matrices are column-major except quad_raw_c.
Exclude data generation, selection, binding and first use of fixed inputs.
Skip only the four prepared calls per layout on main, which predates that API.
Use --rounds 2 to pool two batches in opposite build order.
"""
import argparse
import contextlib
import io
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns


def gram(X, w):
    return dict(value=X.T @ (w[:, None] * X))


def score(X, u):
    return dict(value=X.T @ u)


def worker(reps):
    import numpy as np
    import pandas as pd
    from formulaic import model_matrix
    import XtX

    t = int(os.environ["XTX_THREADS"])
    XtX.options(threads=t)
    assert t in (1, 4) and XtX.options()["threads"] == t
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")
    n = 100_000
    i = np.arange(1, n + 1, dtype=np.int64)

    def column(j):
        z = (7919 * i + 1237 * j) % 1000003
        return ((z * z % 1000003) % 255 - 127) / 128

    u, w = column(40), column(41)
    neg = -((i % 4 + 1) / 4) ** 2
    x, f = column(0), (i * 37 % 100003) % 16
    y = (u * 128).astype(np.int32)
    data = pd.DataFrame(dict(x=x, f=pd.Categorical(f, categories=range(16))))
    for layout in ("dense", "mixed", "interaction"):
        if layout == "dense":
            M = np.asfortranarray(np.column_stack([column(j) for j in range(1, 33)]))
            X = XtX.from_array(M)
        else:
            formula = "~ x + f" if layout == "mixed" else "~ x * f"
            X = model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
            F = (f[:, None] == np.arange(1, 16)).astype(float)
            M = np.column_stack((np.ones(n), x, F))
            if layout == "interaction":
                M = np.column_stack((M, F * x[:, None]))
        np.testing.assert_array_equal(np.asarray(X), M)
        p = M.shape[1]
        B = ((np.arange(p * 8) * 13 % 31 - 15) / 16).reshape((p, 8), order="F")
        b, j = B[:, 0], [p - 1, 1, 2]
        S, A = X[:, j], M[:, j]
        compiled = hasattr(XtX, "design_compile")
        if compiled:
            owner = XtX.design_own(X)
            prepared = XtX.design_prepare(gram, owner, coefficients=None, rows="w")
            bind = XtX.design_compile(score, coefficients=None, fixed="u").bind

        def measure(op, call, ref, rows=None):
            actual = call()
            if rows is not None:
                assert actual.shape == (n,), op
                actual = actual[rows]
            np.testing.assert_array_equal(actual, ref, err_msg=op)
            del actual
            ms = []
            for _ in range(reps):
                start = perf_counter_ns()
                result = call()
                ms.append((perf_counter_ns() - start) / 1e6)
                del result
            print(layout, n, p, op, float(np.sum(ref)), *ms, sep="\t")

        measure("score", lambda: X.T @ u, M.T @ u)
        measure("sums", lambda: X.sum(axis=0), M.sum(axis=0))
        for label, weight in (("signed", w), ("negative", neg)):
            G = M.T @ (weight[:, None] * M)
            measure(label + "_gram", lambda: X.T @ (weight[:, None] * X), G)
            if compiled:
                measure(label + "_prepared", lambda: prepared(w=weight)["value"], G)
        measure("score3", lambda: S.T @ u, A.T @ u)
        measure("signed_gram3", lambda: S.T @ (w[:, None] * S), A.T @ (w[:, None] * A))
        measure("predict1", lambda: X @ b, M @ b)
        measure("predict8", lambda: X @ B, M @ B)
        if compiled:
            for label, response in (("int", y), ("double", y.astype(float))):
                step = bind(owner, fixed={"u": response})
                measure("fixed_" + label, lambda: step()["value"], M.T @ y)

        # Match R's symmetric matrix and sample, including both endpoints.
        V = np.asfortranarray(B @ B.T + np.eye(p))
        V3 = np.asfortranarray(V[np.ix_(j, j)])
        rows = np.arange(513) * (n - 1) // 512
        sample = M[rows]
        ref = ((sample @ V) * sample).sum(axis=1)
        narrow = sample[:, j]
        ref3 = ((narrow @ V3) * narrow).sum(axis=1)
        raw = np.asfortranarray(M)
        measure("quad_raw", lambda: XtX.quadratic_diagonal(raw, V), ref, rows)
        measure("quad", lambda: XtX.quadratic_diagonal(X, V), ref, rows)
        measure("quad3", lambda: XtX.quadratic_diagonal(S, V3), ref3, rows)
        del raw
        if layout == "dense":
            raw_c = np.ascontiguousarray(M)
            measure("quad_raw_c", lambda: XtX.quadratic_diagonal(raw_c, V), ref, rows)
            del raw_c


def driver():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "study"))
    from launch import PY, ROOT, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", nargs="+")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if min(args.reps, args.rounds) < 1 or len(args.builds) != len(set(args.builds)):
        parser.error("Choose positive counts and distinct builds")
    if any(not b.replace("-", "").replace("_", "").isalnum() for b in args.builds):
        parser.error("Supply archived study builds")
    versions = {b: (ROOT / b / "rev").read_text().strip()[:8] for b in args.builds}
    script = Path(__file__).resolve()
    commands = {"Python": [PY, script, "--worker"], "R": ["Rscript", "--vanilla", script.with_suffix(".R")]}
    count = args.rounds * args.reps
    print("language", "threads", "build", "revision", "layout", "n", "p", "op", "median_ms",
          *(f"ms_{i+1}" for i in range(count)), sep="\t", flush=True)
    checksums = {}
    for t in (1, 4):
        env = dict(XTX_THREADS=str(t), OMP_THREAD_LIMIT=str(t), OPENBLAS_DEFAULT_NUM_THREADS=str(t),
                   OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE", OPENBLAS_THREAD_TIMEOUT="1")
        for lang, command in commands.items():
            batches = {}
            for r in range(args.rounds):
                for build in args.builds[::(-1 if r % 2 else 1)]:
                    with contextlib.redirect_stdout(io.StringIO()):
                        output = run(build, [*command, args.reps], t, blas=t, extra=env)
                    for line in output.splitlines():
                        layout, n, p, op, checksum, *ms = line.split("\t")
                        assert len(ms) == args.reps
                        # In addition to the result checks, catch fixture drift between hosts.
                        if checksums.setdefault((layout, op), float(checksum)) != float(checksum):
                            raise ValueError(f"Different fixture for {lang} {layout} {op}")
                        batches.setdefault((build, layout, n, p, op), []).extend(map(float, ms))
            for build in versions:
                nops = 11 if build == "main" else 15
                assert sum(b == build for b, *_ in batches) == 3 * nops + int(lang == "Python")
            for (build, *key), ms in batches.items():
                assert len(ms) == count
                print(lang, t, build, versions[build], *key, median(ms), *ms, sep="\t", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(int(sys.argv[2]))
    else:
        driver()
