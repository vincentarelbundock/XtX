# Sharing the dense weighted product

**The largest win came from fixing ordinary dispatch.** The R and Python
front ends now reach the same dense weighted calculation as compiled
functions on a common matrix. Someone can use that improvement without
preparing a function. The advantage of compiling a whole function varies
by workload.

The [next experiment](COMPARISON.md) separates matrix validation from
execution and revisits the single-thread regression below.

## Ordinary weighted products

The expressions are `crossprod(X, X * w)` and `X.T @ (w[:, None] * X)`.
These medians in milliseconds use four threads with dense XtX designs.
The earlier build was `f7f6f82f` on this branch. The final build was
`cbb655ae`. The table includes signed weights because a general
contraction need not be positive.

| Host | Rows × columns | Positive before | Positive now | Signed before | Signed now |
|---|---|---:|---:|---:|---:|
| R | 200,000 × 10 | 9.18 | 1.09 | 6.38 | 1.09 |
| R | 20,000 × 128 | 11.91 | 4.95 | 10.65 | 4.72 |
| R | 4,000 × 512 | 12.28 | 6.95 | 18.69 | 6.54 |
| Python | 200,000 × 10 | 7.42 | 0.81 | 7.39 | 0.57 |
| Python | 20,000 × 128 | 478.79 | 4.74 | 384.67 | 4.63 |
| Python | 4,000 × 512 | 3,913.90 | 11.85 | 3,865.01 | 10.84 |

The large Python ratios measure a specific dispatch failure. Scaling a
copy of the design caused the old path to treat it as a second operand
and use a general row kernel. Explicit weights already took only 15.70 ms
on the 512-column positive case in the original grid. Ordinary NumPy
matrix multiplication also avoided the slow path. None of these ratios
can be extrapolated to an entire model fit.

[Raw measurements](weighted-results.tsv) include the two weight spellings,
the dense BLAS reference, prepared Hessian-only requests, one and four
threads and every recorded sample. The three XtX paths produced exactly
symmetric matrices for all final cases. The maximum absolute error divided
by one plus the absolute reference entry was 1.37 × 10⁻¹³ or less.

### Trade-offs

The single-thread prepared positive product slowed down at 128 columns
from 8.59 to 9.93 ms in R and from 9.04 to 9.97 ms in Python. At 512
columns, signed products improved from 36.17 to 20.61 ms in R and
36.40 to 22.55 ms in Python on one thread. At four threads the prepared
positive 512-column case took 6.74 ms in R and 12.45 ms in Python, against
7.09 and 11.67 ms previously.

## Complete dense logistic fits

Each arm starts with a dense 20,000 × 128 matrix. Timings include XtX
design construction when used, taking ownership for a prepared function,
compilation, line searches, solves and convergence. All entries are
medians of eight fits after warm-up, in milliseconds.

| Host | Threads | Build | Ordinary XtX | Block | Prepared | Plain matrix |
|---|---:|---|---:|---:|---:|---:|
| R | 1 | Before | 182.44 | 138.22 | 110.59 | 160.11 |
| R | 1 | Final | 134.81 | 151.73 | 130.78 | 229.57 |
| R | 4 | Before | 246.42 | 95.65 | 67.47 | 110.69 |
| R | 4 | Final | 77.92 | 88.11 | 64.26 | 112.23 |
| Python | 1 | Before | — | 79.48 | 79.64 | 92.99 |
| Python | 1 | Final | 72.38 | 87.38 | 86.07 | 91.75 |
| Python | 4 | Before | — | 44.52 | 44.22 | 39.69 |
| Python | 4 | Final | 33.72 | 36.28 | 36.37 | 41.29 |

[Fit records](dense-fits.tsv) also include the intermediate build
`d29e16e4` with the new product and the previous serial input checks.
Moving checks into the common executor coincided with faster four-thread
Python fits and slower single-thread fits in both languages. The runs
were separate, and the plain matrix control also varied, especially in
R. The timing data do not isolate the exact cost of the checks.

The R driver uses case weights and offsets and calls the downstream
`xo_products()` for the block. Python uses an unweighted objective.
Compare methods within one language. Every method took seven steps
and 18 calls in R and five steps and 14 calls in Python. Both rejected
three trials. The maximum final coefficient difference against the host
matrix reference was below 5 × 10⁻¹⁷. The old ordinary Python fit was
omitted because the individual cross-products were slow.

## What changed in the code

1. [R](../../r/R/algebra.R) and [Python](../../python/src/XtX/_algebra.py)
   recognize a single right-hand scale on the same dense storage. The R
   bridge checks matrix identity, and Python reuses its weighted
   cross-product method. A same-sized second design does not qualify.
   Nonfinite inputs can still require host-specific fallback. The R
   shortcut respects a non-default `matprod` setting.
2. [The dense update](../../c/src/tiles.c) reads a row tile and scales
   strips of up to 32 columns. Each BLAS multiplication covers the upper
   triangle for its strip, including some redundant work inside diagonal
   blocks. Workers combine accumulators and mirror once. Direct calls
   enter through `xtx_dense_weighted` without building a graph.
3. Both signs use one-sided scaling. With rows `(1, 2^52)` and
   `(1, 1 - 2^53)` and weights `(2, 1)`, the off-diagonal must be 1.
   Multiplying each side by a rounded square root can spoil that result.
   A finite triple can also survive an intermediate overflow or
   underflow. Exceptional terms reuse `xtx_weighted_entry` from the
   [row kernels](../../c/src/rows.c). This does not guarantee exact
   summation under arbitrary cancellation.
4. Both host bindings now call `xtx_expr_run` for compiled row programs.
   The executor checks coefficients and outputs, validates dense inputs
   inside the tile workers and skips unrequested dense projections and
   transpose products. Only prepared functions retry tiny derivative
   multipliers in scaled bands. Blocks retain their existing fallback.

The executor consolidation alone removed 20 net maintained production
lines. Across the full change since `f7f6f82f`, including bindings and
the numerical safeguards, 248 lines were added and 149 removed. This
counts core code once. Centralizing numerical decisions succeeded for
this operation. Overall code size grew.

### Factor regression checks

[All 16 warm factor cells](repeat-shared.tsv) met the 1.25 limit with
prepared-to-block ratios of 0.505 to 1.032. In the matched R convergence
test, [200k rows](recheck200000.tsv) took 32.68 ms prepared versus
57.36 ms in a block. At [5M rows](recheck5000000.tsv), medians were
487.48 and 483.83 ms respectively. The prepared version won 11 of 17
large pairs despite the higher median. All matched coefficients were
identical. Together with the earlier results, this gives little evidence
of a dependable large-fit speedup.

## Reproduction

Use the [build instructions](README.md#reproduction) first. The scripts
use simulated data, report XtX threads explicitly and run one host at a
time. The standard grid has nine warm observations per method in
alternating order. A pilot above 150 ms is labeled cold and retained
once. For the four-thread slow Python baseline we reran the two wider
cases with three warm observations each. Those rows are labeled
`oldwarm` and are used in the first table. The other batches in the
raw file are `before`, `after` for the intermediate build and `final`.

```sh
ulimit -c 0
export R_LIBS="$PWD/.arch/lib" MALLOC_ARENA_MAX=2
REPS=9 bash notes/architecture/weighted.sh > .arch/weighted.tsv
for t in 1 4; do
    export OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t
    Rscript notes/architecture/fit.R ../XtX.fit/R/objective.R --dense > ".arch/dense-R-$t.tsv"
    python/.venv/bin/python notes/architecture/dense-fit.py > ".arch/dense-py-$t.tsv"
done
```

For the baseline, use these same measurement scripts with packages built
from `f7f6f82f`, adding `--skip-ordinary` to the Python fit. The benchmark
script gets its revision from the checkout. Label measurements by the
loaded build if the harness and installed code come from different
revisions. To repeat the slow baseline separately, use

```sh
REPS=3 CAP_MS=20000 THREADS=4 LANGUAGES=python \
    bash notes/architecture/weighted.sh 128 512 > .arch/oldwarm.tsv
```
