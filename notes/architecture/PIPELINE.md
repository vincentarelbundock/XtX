# Shared row execution

## Unverified changes through 3c2fcde2

The [pipeline guide](PLANNER.md) describes the current implementation.
An ordinary second function replaces the clustered-score switch. The
same compiler now builds ordinary operation templates, prepared steps
and the row portions of blocks. A design can retain a validated snapshot
for subsequent bindings. The DuckDB block route remains opt-in.

The production directories counted below gained 3,381 lines and lost
2,367 relative to bcdb4323, a net increase of 1,014. Compared directly
with main at 4f94fb5e, the net increase is 1,289 lines. The branch has
not achieved the size goal. The results below are historical and do
not validate these changes.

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
