"""Count traversals by construction. Compare explicit reuse, packing and validation."""
import os
import time
import tracemalloc

import numpy as np
import XtX


def trial(n, groups, p):
    rng = np.random.default_rng(40)
    a = rng.normal(size=(n, p))
    g = XtX.design_groups(XtX.from_array(a), rng.integers(groups, size=n))
    y = rng.normal(size=(4, n))

    def counts(mode):
        with XtX.design_fuse() as f:
            if mode == 0:
                values = [g.counts for _ in range(4)]
            else:
                codes = g.codes.copy() if mode == 2 else g.codes
                count = g.counts
                values = [count] + [count.copy() if mode == 1 or np.array_equal(g.codes, codes)
                                    else g.counts for _ in range(3)]
            f.output(v=values)
        return f["v"]

    def sums(mode):
        with XtX.design_fuse() as f:
            if mode == 0:
                values = [g.T @ a for _ in range(4)]
            else:
                values = [g.T @ a] * 4
            f.output(v=values)
        return f["v"]

    def distinct(mode):
        with XtX.design_fuse() as f:
            if mode == 0:
                values = [g.T @ col for col in y]
            else:
                z = g.T @ (y.T if mode == 1 else np.column_stack(y))
                values = [z[:, j] for j in range(4)]
            f.output(v=values)
        return f["v"]

    for fn, modes in ((counts, ("separate", "shared", "validate")), (sums, ("separate", "shared")),
                      (distinct, ("separate", "view", "pack"))):
        expected = fn(0)
        elapsed = np.empty((7, len(modes)))
        for i, row in enumerate(elapsed):
            for j in np.roll(np.arange(len(modes)), i):
                start = time.perf_counter_ns()
                fn(j)
                row[j] = (time.perf_counter_ns() - start)/1e6
        for j, name in enumerate(modes):
            tracemalloc.start()
            out = fn(j)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            np.testing.assert_allclose(out, expected, atol=1.e-11)
            assert not np.shares_memory(out[0], out[1])
            print(n, groups, p, fn.__name__, name, round(np.median(elapsed[:, j]), 4), peak, sep=",")


def mutation():
    a = np.arange(4.)
    g = XtX.design_groups(XtX.from_array(a[:, None]), np.array([1, 1, 2, 2]))
    with XtX.design_fuse() as f:
        first = g.T @ a
        second = g.T @ a
        counts = g.counts
        np.testing.assert_array_equal(f.compute(first), [1., 5.])
        g.codes.base[1] = 2
        a[1] = 7.
        np.testing.assert_array_equal(f.compute(second), [0., 12.])
        np.testing.assert_array_equal(counts, [2, 2])
        np.testing.assert_array_equal(g.counts, [1, 3])
    g.codes.base[1] = 0
    with np.testing.assert_raises(ValueError):
        g.T @ a


if __name__ == "__main__":
    XtX.options(threads=int(os.environ["OMP_NUM_THREADS"]))
    from XtX._options import n_threads
    assert n_threads() == int(os.environ["OMP_NUM_THREADS"])
    mutation()
    print("n,groups,p,work,mode,median_ms,peak_bytes")
    for n, groups, p in [(128, 8, 2), (250000, 64, 8), (250000, 8192, 2)]:
        trial(n, groups, p)
