"""Compare two archived Python builds, one with the exploratory partition.diff.

Run at the repository root. Each timed worker prints the elapsed time of
each ordinary weighted Gram and a digest covering separate correctness probes.
"""
import gc
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "website/benchmarks/profile"))


def products(X, w):
    return dict(H=X.T @ (w[:, None] * X), v=X.T @ w)


def worker(threads):
    import numpy as np
    import pandas as pd
    from formulaic import model_matrix
    import XtX
    from memory import heap_meter

    XtX.options(threads=threads)
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")
    assert XtX.options()["threads"] == threads
    meter = heap_meter() if "XTX_HEAP" in os.environ else None
    for levels in (64, 256, 512):
        rng = np.random.default_rng(14)
        n = 100000
        data = pd.DataFrame(dict(f=pd.Categorical(rng.permutation(np.arange(n) % levels)),
                                 x=rng.normal(size=n)))
        w = rng.uniform(.1, 1.1, n)
        X = model_matrix("~ x * f", data, materializer=XtX.FormulaicMaterializer)

        def gram():
            return X.T @ (w[:, None] * X)

        warm = gram()
        if meter:
            result, peak, allocated = meter(gram)
            np.testing.assert_array_equal(warm, result)
            print("heap", levels, peak, allocated)
            del warm, result
            continue
        del warm
        gc.collect()
        for i in range(15):
            start = perf_counter_ns()
            result = gram()
            elapsed = perf_counter_ns() - start
            del result
            print("ms", levels, i + 1, elapsed / 1e6)
        digest = hashlib.sha256()
        step = XtX.design_prepare(products, X, coefficients=None, rows="w")
        for case in ("positive", "signed", "wide", "extreme"):
            if case == "signed":
                w[1::2] *= -1
            elif case == "wide":
                w[:4] = [2.**75, 1., -2.**75, 2.**-500]
            elif case == "extreme":
                w[:4] = [1.e140, 1., -1.e140, 1.e-310]
            G = gram()
            S = step(w=w)
            for out in (G, S["H"], S["v"], step(w=w, outputs="H")["H"]):
                assert np.isfinite(out).all()
                digest.update(out.tobytes())
            assert np.array_equal(G, G.T) and np.array_equal(S["H"], G)
            if case == "positive" and levels == 64:
                M = np.asarray(X)
                np.testing.assert_allclose(G, M.T @ (w[:, None] * M), rtol=1e-10, atol=2e-9)
                del M
        print("digest", levels, digest.hexdigest())
        del S, out, G, step, X


def compare(source, candidate):
    from contextlib import redirect_stdout
    from run import CPUS, PY, run, thread_env
    from memory import worker_env

    with tempfile.TemporaryDirectory(dir=".arch/study") as tmp:
        profile = worker_env(Path(tmp))
        print("threads\tbuild\torder\tlevels\trep\tms\tpeak_bytes\tallocated_bytes\tdigest")
        for t in (1, 4):
            hashes = {}
            heap = {}
            for i, build in enumerate((source, candidate, candidate, source), 1):
                def launch(extra):
                    with redirect_stdout(sys.stderr):
                        text = run(build, [PY, __file__, t], t, t, cpus=CPUS[t],
                                   extra={**thread_env(t), **extra})
                    return [line.split() for line in text.splitlines()]

                batch = launch({})
                if i <= 2:
                    for kind, k, peak, allocated in launch(profile):
                        assert kind == "heap"
                        heap[build, k] = (peak, allocated)
                for kind, k, *values in batch:
                    if kind == "digest":
                        assert hashes.setdefault(k, values[0]) == values[0]
                for kind, k, *values in batch:
                    if kind == "ms":
                        peak, allocated = heap[build, k] if i <= 2 and values[0] == "1" else ("", "")
                        print(t, build, i, k, *values, peak, allocated, hashes[k], sep="\t")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(int(sys.argv[1]))
    else:
        compare(*sys.argv[1:])
