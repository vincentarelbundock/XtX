# Shared row execution

## Structured kernel experiment at bfdd3f4c

The [factor experiment](moments/README.md) reached parity with main
using ordinary double sums. Compensated sums missed the performance
target in six of eight cases. Both approaches lost a small product
residual that the draft retains on this host. A nonnegative-weight
shortcut also changed the score when the Hessian was selected.
We kept the existing executor and added regression tests to both
languages. The experimental patches in the notes stay out of the builds.

## Factor measurements through 98846a60

**Keep the PR in draft.** The changes cut warm times by 27–33% for
200k and 5M rows. Four of ten cases met the 1.25× target against main.
Both tiny cases and both 200k R cases passed. The two-factor Python step
at 5M still takes almost twice as long as main.

### Complete R logistic fits

[Fit data](factor-fits.tsv) from [fit.R](fit.R) with `--time` and
`matched`. Each build ran 17 measured fits after one warmup, starting
from a constructed design with one 100-level factor and a numeric column.
Times include setup, line searches, solves and convergence. Main uses
XtX.fit's objective. Prepared builds use the equivalent row function.
The downstream code still needs migration.

| Rows | Main | Previous draft | Factor changes | With shared checks | Final setup |
|---|---:|---:|---:|---:|---:|
| 200k | 42.4 | 31.1 | 27.7 | 24.9 | 3.2 |
| 5M | 486.9 | 636.5 | 572.1 | 512.0 | 36.6 |

All times are medians in milliseconds. All builds converged with the
same counts of iterations, rejected proposals and objective calls.
The largest absolute coefficient difference from main was 3.9e-16.
These are separate process runs. Treat the remaining 5% gap at 5M
cautiously given run-to-run variation.

### Warm logistic steps

[Individual samples](factor-steps.tsv) from [bench.R](bench.R) and
[bench.py](bench.py) include prediction, logistic arithmetic, gradient
and Hessian. They exclude preparation. Main runs the block at 4f94fb5e.
The previous draft is 1e1c23be. Commit 3545072e includes both factor
changes and 98846a60 also shares checks across live arithmetic.
The largest scaled difference against the benchmark references was
5.2e-14. The references use the structured design to avoid materializing
large matrices.

| Case | R main | R previous | R final | Python main | Python previous | Python final |
|---|---:|---:|---:|---:|---:|---:|
| 100 rows | 0.436 | 0.024 | 0.024 | 0.049 | 0.007 | 0.006 |
| 200k one factor | 0.885 | 0.914 | 0.670 | 0.409 | 0.821 | 0.582 |
| 200k two factors | 1.099 | 1.521 | 1.046 | 0.514 | 1.399 | 0.959 |
| 5M one factor | 12.048 | 23.494 | 16.411 | 9.204 | 21.409 | 15.051 |
| 5M two factors | 15.095 | 38.483 | 26.303 | 11.868 | 34.929 | 23.399 |

All runs used four XtX and BLAS threads pinned to CPUs 0, 2, 4 and 6.
For 100 rows each process ran 101 measured calls. At 200k and 5M we
pooled 41 and 15 calls per process respectively. First we ran main,
previous and 3545072e in both orders. Then we ran 98846a60, main,
previous and 98846a60. Each process had one warmup. The table retains
all timed calls including a slow previous Python run at 200k.

### Ordinary operations

[Separate calls](factor-operations.tsv) used the same 200k designs,
precomputed coefficients, residuals and weights, and 41 measured calls
per operation after one warmup. These are short diagnostic runs.

* With two factors, Python prediction fell from 0.195 to 0.091 ms and
  the score from 0.354 to 0.175 ms. The weighted product stayed near
  0.182 ms. Main's score was 0.089 ms.
* R's two-factor weighted product fell from 0.887 to 0.635 ms. Main
  took 0.352 ms. Prediction and score changed little.

### What changed

The executor separates numeric projections from level lookups, decodes
common contrasts by subtraction and updates pairs of numeric products
in row order. It uses compensated additions for eligible indicator cells
and chooses storage per product. The [execution guide](PLANNER.md) covers
overflow retries and shared nonfinite checks. The new tests exercise an
overflowing intermediate passed to a logistic function and a mixed
product requested alongside a cancellation-sensitive score.

Compensation has a limited scope. With a factor and a dense column of
ones, the general mixed product still loses the unit in 1e20 + 1 − 1e20
on this machine. The compensated indicator score retains it. This is
tracked in kata wn31.

Both packages rebuilt. The standard R suite returned 28,002 checks in
158 files with no failures. Python reported 3,331 passes and 349 skips.
The C source copies passed `make sync-check`.

## Compact term accumulators through e0bf8f4c

**Keep the PR in draft.** The larger factor cases still miss the 1.25×
target. The new layout reduces per-worker memory and improves several
timings. The five-million-row fit still spends most of its time executing
the mathematics. The production directories are 1,218 lines smaller than
main at 4f94fb5e, counting each C source once.

### Complete logistic fits

Median milliseconds from [17 R fits per build](packed-fits.tsv) after one
warmup. Timings include method-specific setup, backtracking, solves and
convergence from a constructed design. Each process used CPUs 0, 2, 4, 6
and four XtX and BLAS threads. Main runs XtX.fit's original objective.
The draft runs the corresponding prepared mathematics. The existing
downstream block still needs migration.

| Rows | Main | Draft | Main setup | Draft setup | Largest coefficient difference |
|---|---:|---:|---:|---:|---:|
| 200k | 43.9 | 31.2 | 0.43 | 3.18 | 8.4e-17 |
| 5M | 456.3 | 623.5 | 21.94 | 35.93 | 3.9e-16 |

### Warm logistic steps

Median milliseconds for gradient and Hessian. Same four cores and thread
settings. The [raw results](packed-steps.tsv) use the same cases as the
earlier pinned runs. There are 101 measured calls for 100 rows and 21 for
200k. A 5M Python run varied from 21 to 41 ms. For every 5M case we ran
two further process pairs in opposite orders, including all 63 measured
calls per build in the median.

| Case | R main | R draft | Python main | Python draft |
|---|---:|---:|---:|---:|
| 100 rows | 0.477 | 0.025 | 0.050 | 0.007 |
| 200k one factor | 0.953 | 0.922 | 0.394 | 0.833 |
| 200k two factors | 1.107 | 1.520 | 0.620 | 1.370 |
| 5M one factor | 12.001 | 23.021 | 9.057 | 21.133 |
| 5M two factors | 15.138 | 38.088 | 11.799 | 34.933 |

### Why these changes

For an intercept, x and a 100-level treatment-coded factor, a worker now
uses 201 extended-precision Gram cells instead of 10,201. The intercept
and x use three cells and each has a vector of 99 products with the
factor. Binary squares reuse the intercept products. Distinct factors
use a rectangular table. The final matrix still has its full dimensions.
The [execution guide](PLANNER.md) describes how the same instructions
select this layout, the general iterator, dense kernels or SQL.

Two temporary arithmetic experiments used 11 calls per case in Python.
Summing 4,096 rows in double before merging in extended precision took
14.2 and 21.1 ms at 5M for one and two factors, but lost the unit in
1e16 + 1 − 1e16. A second prototype compensated indicator updates with
TwoSum, handled large weights in extended precision, and left numeric
products in extended precision. It recovered the unit and took 19.3
and 39.8 ms versus 20.4 and 33.8 ms in a short extended-precision run.
Neither justified switching. Both prototypes were discarded. Tests now
cover cancellation and extreme magnitudes where long double supports them.

### R ownership

Eagerly copying every column at design construction increased median
construction plus first bind from about 28 to 31 ms in a short 5M
comparison. R now tracks materialized columns at construction and reuses
validated conversions. Borrowed columns are copied at binding. The
[script](ownership.R) and [separate timing data](ownership.tsv) show
seven repetitions after warmup. Both use 5M rows and a compiled function.

* For an owned integer sequence and factor, prior validation costs about
  13 ms. First binding after validation takes 0.24 ms and subsequent
  binding takes 0.03 ms with the response supplied at evaluation.
* For a borrowed normal vector and a factor, first binding including
  validation takes about 12.5 ms and construction plus binding about
  30 ms. Binding a fixed response on the cached design costs about 8 ms
  in both cases. The two designs have different data and conversion costs.

### Checks

The installed R suite passed 27,982 checks in 158 files. Python passed
3,328 tests with 349 skips. After those runs, ten additional R checks and
one Python test passed for signed rectangular products, including output
selection and reordering. No downstream package was edited.

## Factor execution through e5c603e5

The row executor now reads mapped terms by column. A numeric term has a
fixed coefficient index. A factor selects at most one index per row.
Each panel resolves these indices once and shares them across projections
and reductions. Pairwise products still use long double sums. A binary
column squared is the same column, so its diagonal can reuse the intercept
product. Designs with general contrasts, grouped programs and quadratic
forms retain the general iterator. Both paths share the same instructions.

### Fit and binding costs

Using the same four-thread comparison as below, 17 measured R fits per
build with setup, backtracking and convergence gave the following medians
in milliseconds. The draft was ff48e1e8 and the subsequent storage change
was Python only. No CPU affinity was set for these fits.

| Rows | Main | Draft | Largest coefficient difference |
|---|---:|---:|---:|
| 200,000 | 43.5 | 42.4 | 8.4e-17 |
| 5 million | 459.9 | 683.5 | 3.9e-16 |

The 5M fit previously took 1,098 ms. Median setup was 32 ms in this run.
Removing setup alone cannot close the gap. See [individual runs](mapped-fits.tsv).

In a separate 5M one-factor experiment with the function already compiled,
the first bind took 116 ms in R and 3.35 ms in Python. The median of 101
subsequent bindings with the response passed dynamically was 0.030 ms
in R and 0.0034 ms in Python. Binding a fixed response instead cost 10.2
and 2.91 ms respectively over seven repetitions. The initial R snapshot
still copies variables and validates them. A borrowed Python array still
requires a copy. Reuse the binding across iterations.

### Warm steps on the same four physical cores

Median milliseconds for one logistic gradient and Hessian on main
4f94fb5e and draft e5c603e5. Each build ran in its own process pinned
to CPUs 0, 2, 4 and 6 with four XtX and BLAS threads. The benchmark
scripts used 101 repetitions at 100 rows and 21 elsewhere. The earlier
unpinned timings below are historical. [Raw measurements](mapped-steps.tsv)
include numerical errors and peak process RSS.

| Case | R main | R draft | Python main | Python draft |
|---|---:|---:|---:|---:|
| 100 rows | 0.437 | 0.026 | 0.049 | 0.009 |
| 200k one factor | 0.879 | 1.074 | 0.392 | 0.919 |
| 200k two factors | 1.027 | 1.879 | 0.521 | 1.584 |
| 5M one factor | 11.89 | 24.27 | 8.92 | 21.65 |
| 5M two factors | 15.14 | 40.13 | 11.65 | 37.20 |

Only three of ten comparisons meet 1.25 times main. Peak RSS with two
factors and 5M rows was 366 MiB in both Python processes, versus 407
and 501 MiB in R. The production directories are 1,317 lines smaller
than main excluding synced copies. Keep this experiment in draft.
The next performance question is how to reduce the cost of indexed
long double updates while preserving cancellation and range behavior.

### Downstream migration

The default Python run passed 3,327 tests with 349 skips. The installed
R suite passed 27,962 checks. The updated prepared file passed 736 checks
separately, including nine new checks against dense matrices.

Two original XtX.fit functions failed with the new R block grammar.
No downstream files were changed.

| XtX.fit location | Action |
|---|---|
| R/objective.R 95–112 | Move control flow and the rows callback outside the block, or bind each ordinary objective once and select outputs at evaluation. The separate-process traces below cover logistic and Poisson. |
| R/gaussian_reduce.R 20–25 | Compute WD and wz outside the block. Use crossprod(D, WD), crossprod(D, wz) and sum(z * wz). Verified against dense moments with and without weights. |
| R/reduce.R 139 and R/optim_smooth.R 115 | The existing weights argument still works on this branch. Both matrix checks can be removed by using crossprod(D, D * h) and crossprod(P$X, P$X * h). |

## Verification at adf8872c against main 4f94fb5e

**Keep the PR in draft.** Factor throughput regressed sharply. The maintained
production directories are 1,452 lines smaller than main excluding synced C
copies. Another deletion pass can wait until we understand the regression.

Both packages built. The updated R suite reported 27,962 results and zero
failures. Python reported 3,323 passes and 349 skips. These suites reflect
the new block contract. Existing XtX.fit code uses conditionals and a helper
inside a braced block and still needs migration. Running its original products
on main and the draft prepared functions separately gave matching logistic
and Poisson solver trajectories, including two rejections in 15 calls each.
The largest scaled gap across coefficients, values, gradients and Hessians
was below 9e-14.

For one grouped score product over 20,000 rows and 3,000 groups, both hosts
logged one statement, one sequential scan in DuckDB EXPLAIN and one returned
row. The result agreed with direct SQL. The cancellation fixture now yields
scores 1 and 0.25 and product 1.0625. The private SQL path sums integer parts
in BIGNUM and fractional parts with fsum. Its cost, portability and accuracy
for other inputs need review.

### Complete logistic fits

Four threads, median milliseconds including setup and backtracking.
Eight measured dense fits and 17 factor fits after warmup. Separate processes
per revision. The dense runs start with a matrix, the factor runs with an
existing design. See [fit instructions](README.md) and [Python](dense-fit.py).

| Case | Main block | Draft prepared | Draft ordinary |
|---|---:|---:|---:|
| R dense 20k × 128 | 83.7 | 72.1 | 63.4 |
| Python dense 20k × 128 | 46.3 | 49.7 | 42.3 |
| R one factor 200k | 49.8 | 50.2 | — |
| R one factor 5M | 459.1 | 1098.4 | — |

### Warm logistic gradient and Hessian

Four threads, separate processes, 101 repetitions at 100 rows and 11
elsewhere. These are single-machine measurements. The 1.25 ratio fails
on every non-tiny factor case measured here. Peak process RSS for 5M
two-factor rows rose from 407 to 496 MiB in R and 366 to 442 MiB in Python.
The raw timings, single preparation measurements, memory and errors are
in [verification.tsv](verification.tsv).

| Case | R main | R prepared | Python main | Python prepared |
|---|---:|---:|---:|---:|
| 100 rows | 0.451 | 0.030 | 0.051 | 0.012 |
| 200k one factor | 1.40 | 4.35 | 0.75 | 4.03 |
| 200k two factors | 1.54 | 6.23 | 0.95 | 3.25 |
| 5M one factor | 12.69 | 55.33 | 16.37 | 58.47 |
| 5M two factors | 17.33 | 81.77 | 12.14 | 92.67 |

A separate four-thread Python profile over 411 two-factor steps at 200k
rows attributed 45% of sampled user cycles to run_rows, 11% to
component_entries and 9% to xtx_core_all_finite. This locates the work
without establishing a cause. Next isolate the cost of gathering active
entries into full-width panels and accumulating each reduction. Keep
the common mathematical program and compare physical execution strategies.

## Shared execution through 1ab8ca3c

Ordinary row primitives, captured reductions and prepared functions enter
through `xtx_run_rows` in R and `RowProgram.execute` in Python. The core
checks the axes and computes native output dimensions for both bindings.
Each block receives one ordered list of remaining host calls. Analysis
executes the plan it reports. R preview still traces host calls for
compiled reductions and can report different SQL.

Removed the augmented Gram and joint prediction interfaces, duplicate
dense weighted bindings and private R tile products mode. The public
tile callback remains. The R Gram operator can now read rows separately
for the diagonal and transpose. Check memory use, numerical agreement,
scan counts and full fits before drawing performance conclusions.

This pass removed 579 net production lines. With generated C copies
excluded the branch is 1,510 lines smaller than main at 4f94fb5e and
1,785 smaller than bcdb4323. This revision has not been built or tested.

## SQL planning after 900221f6

The [pipeline guide](PLANNER.md) describes the current draft. The core
no longer parses generated SQL to rediscover and merge reductions.
Both hosts run the remaining calls in dependency order. Named calls
run in order and each sends its own queries.

Reusing an identical expression and sharing a scan between different
reductions are separate capabilities. A compiled DuckDB row program can
emit several selected products in one statement. Calls outside that
program may now need more scans. Live DuckDB block compilation remains
opt-in because of cancellation risk. Grouping by different keys stays
separate. No current scan counts or numerical results have been verified.

Excluding generated C copies, the production directories below lost
2,220 net lines since f0889088. They are 1,206 lines smaller than
bcdb4323 and 931 lines smaller than main at 4f94fb5e. Earlier timings
and checks below predate these changes.

## Measurements at aeecb1ba

This draft uses the same result records for ordinary local primitives,
captured row passes and reusable functions. DuckDB renders the selected
reductions of a prepared function. The broader remote block scheduler,
dense matrix-vector calls and some structured kernels remain separate.

Compared with the branch point bcdb4323 the production directories
c/src, c/include, r/R, r/src and python/src/XtX gained 3,015 lines and
lost 2,294, excluding the two generated copies of the C core. The net
increase is 721 lines. Main has also changed since that branch point.

## Checks

- Both packages built. The six focused R files passed 1,192 checks.
  They cover dense_vectors, dense_weighted, struct_quad, prepared,
  graph_tile_eval and graph_tile_compiler.
- Six Python files passed 175 tests. They cover dense_vectors,
  dense_weighted, quad_dispatch, algebra, tiled and prepared.
- The standalone planner checks passed, as did 3,000 generated graphs
  under ASan and UBSan. These exercise planning and dependency selection.
- The prepared tests include rebinding, grouped results and score
  cross-products on local and DuckDB designs. The two-predictor Gaussian
  checks compare both gradients and all blocks of the local Hessian
  against finite differences of a dense log density.

**Release blocker.** In a separate one-thread check, one group with an
intercept and contributions 1e16, 1, −1e16 gave 1 locally and 0 in
DuckDB. The outer cross-product was also 0 in SQL. The new path uses
DOUBLE sums. Keep this interface private until it can preserve the
residual or safely decline such calculations.

These checks omit the full suites, downstream fits, the large performance
grid and cross-platform validation. Extended precision varies by platform.
Local grouping can require one accumulator per group per worker.

## Full logistic step

Warm median milliseconds at aeecb1ba, nine alternating measurements per
method after a first call. Preparation is one separate cold observation
including compilation and binding. The block column uses this branch.
These measurements do not establish a win over main.

| Host and design | Ordinary | Block | Prepared | Preparation |
|---|---:|---:|---:|---:|
| R factor 200,000 × 101 | 7.06 | 3.03 | 2.35 | 4.64 |
| Python factor 200,000 × 101 | 6.99 | 4.30 | 4.16 | 1.28 |
| R dense 2,000 × 128 | 0.90 | 1.40 | 0.79 | 10.54 |
| Python dense 2,000 × 128 | 0.62 | 0.77 | 0.68 | 1.00 |
| R dense 20,000 × 128 | 6.11 | 7.31 | 6.19 | 122.74 |
| Python dense 20,000 × 128 | 5.75 | 6.37 | 6.51 | 3.41 |

The [raw measurements](pipeline.tsv) also include gradient-only calls
and two five-repeat diagnostic runs. At fda5bbd2 the dense 2,000-row
prepared step used scalar column pairs and took 18.24 ms in R and
16.94 ms in Python. At 255b94ae it reused the weighted matrix kernel and
took 0.78 and 0.71 ms. Factor timings varied substantially between runs.
The largest scaled discrepancy in the final run was below 6e-14. Factor
references use XtX operations, so this timing check alone cannot detect
shared decoding errors.

Run sequentially with both packages installed from this checkout.

```sh
ulimit -c 0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export METHODS="dispatch block prepared" OUTPUTS="gradient full"
export REVISION=$(git rev-parse --short HEAD)
for size in 'f 200000' '128 2000' '128 20000'
do
    Rscript notes/architecture/bench.R $size 9
    python/.venv/bin/python notes/architecture/bench.py $size 9
done
```
