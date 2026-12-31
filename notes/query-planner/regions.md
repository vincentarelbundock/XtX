# Gram destinations in the in-memory planner

Keep physical kernels specialized. Share a logical description of destinations. The current structured path already shares much of the numerical work. There is a specific opportunity to reuse moments when both a diagonal and a selection survive.

## Where to simplify

- [schedule and plan_reductions](../../c/src/plan.c) propagate a union of demands. A full reader preserves the Gram. Projected readers of one unweighted external design are collected as selections, while the diagonal can go to a panel or its own step.
- [run_gram](../../c/src/structured.c) already covers a symmetric square, a split rectangle between two designs, a square with a separate response rectangle, and scattered symmetric coordinates. Its split, K, pa, pb, rhs and dest arguments describe mutually constrained layouts. A tagged destination with constructors for these existing layouts could make invalid combinations unrepresentable. Derive the pair iterator, dense accumulator shape and final scatter from that layout. Keep rectangular output contiguous.
- A destination alone does not prune computation. For scattered structured coordinates, gram_plan builds the full moment plan. gram_sum_assemble and gram_block route results through add_cell, which does a binary search per emitted contribution. A future optimization could skip unrequested term pairs **before** building moments. Use the same iterator for the sizing pass, moment IDs and assembly, or pair_moments will read the wrong IDs. Dense tiles and the workspace admission checks also need to agree with that iterator.
- [xtx_core_gram_diag](../../c/src/contract.c) needs only the sum over terms of levels times numeric columns in moment entries. It contracts squared contrasts directly. With eight distinct 32-level main effects and an intercept, this is 257 entries. A full structured plan also considers 28 cross-factor tables with 1,024 entries each. Encoding the diagonal as 249 pairs saves output space while still asking the moment planner for those tables.
- [xtx_rows_gram_pairs](../../c/src/rows.c) handles direct numeric dots and sparse fallback. Keep this path when moment tables do not fit. Expanding a compact rectangle into coordinates requires extra storage proportional to its area.

## Equivalent requests on the current Python build

Median milliseconds over 16 interleaved runs, 30,003 observations, one BLAS worker. The worker setting is a maximum. Each row compares a diagonal against the same positions as pairs, then a diagonal plus disjoint off-diagonal entries against one combined set of pairs. Timings include graph capture, execution and collecting results, including concatenating separate outputs. They measure existing alternatives, without a new C implementation.

| Design | Columns | Workers | Diagonal | As pairs | Separate requests | Combined pairs |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 128 | 1 | 1.305 | 3.758 | 3.211 | 3.870 |
| Dense | 128 | 4 | 1.330 | 1.973 | 2.758 | 1.985 |
| Continuous × factor | 64 | 1 | 0.074 | 0.124 | 0.178 | 0.125 |
| Continuous × factor | 64 | 4 | 0.079 | 0.132 | 0.179 | 0.135 |
| Eight factors | 249 | 1 | 0.172 | 0.739 | 0.837 | 0.735 |
| Eight factors | 249 | 4 | 0.171 | 0.754 | 0.726 | 0.602 |

A second run reproduced all directions. Other workloads ran concurrently, so treat the timings as exploratory. The largest absolute difference in a separate numerical check was about 2.04e-10 on dense sums of squares. The two reductions round differently. A forced universal pair route would lose on every diagonal-only case, and the dense combined request changed direction across worker settings.

The next narrow trial should let a structured selection already computing all moments also fill an outstanding unweighted diagonal, before any term pruning. Require the same design and no existing panel or full output supplying the diagonal. Confirm fallback, nonfinite inputs, cancellation, contrast handling and rounding in both hosts. Once term pruning exists, include diagonal demand in the iterator. No fitted crossover follows from this experiment.

## Replay

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python/.venv/bin/python - <<'PY'
from statistics import median
from time import perf_counter_ns
import numpy as np, pandas as pd, XtX
from formulaic import model_matrix
rng = np.random.default_rng(57)
def evaluate(mode):
    with XtX.design_fuse() as f:
        g = d.T @ d
        if mode == 0: result = np.diag(g)
        elif mode == 1: result = g[j, j]
        elif mode == 2: result = (np.diag(g), g[a, b])
        else: result = g[u, v]
        value = f.compute(result)
    return np.concatenate(value) if mode == 2 else value
n = 30003
frame = pd.DataFrame({f"f{i}":pd.Categorical(rng.integers(32,size=n)) for i in range(8)})
frame["x"] = rng.normal(size=n)
for label in ["dense", "x*f0", "+".join(frame.columns[:8])]:
    d = (XtX.from_array(np.asfortranarray(rng.normal(size=(n,128)))) if label == "dense"
         else model_matrix("~"+label, frame, materializer=XtX.FormulaicMaterializer))
    j = np.arange(d.p)
    a,b = j[::4],j[1::4]
    u,v = np.r_[j,a[:len(b)]],np.r_[j,b]
    a = a[:len(b)]
    for threads in [1,4]:
        XtX.options(threads=threads)
        for m in (0,2):
            np.testing.assert_allclose(evaluate(m),evaluate(m+1),rtol=1e-10,atol=1e-10)
        t = [[],[],[],[]]
        for r in range(16):
            for m in np.roll(np.arange(4),r):
                start = perf_counter_ns()
                evaluate(m)
                t[m].append((perf_counter_ns()-start)/1e6)
        print(label,d.p,d.structured,threads, *(round(median(x),3) for x in t))
PY
~~~
