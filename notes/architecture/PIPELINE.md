# Shared row execution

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
