# Quadratic diagonals and parallel reductions

## Fused quadratic forms

Keep `quadratic_diagonal(X, V)` for stand-alone requests, including remote
columns. Use `design_eval()` when a callback needs a quadratic form and a
linear predictor for the same rows. For example, a leverage-adjusted
score can consume q directly.

```r
library(XtX)
X <- design_matrix(~ wt + hp, mtcars)
P <- design_prepare(X)
V <- solve(crossprod(as.matrix(X)))
b <- c(20, -1, 0)
a <- design_eval(P, b, function(eta, rows, order, q) {
    list(gradient = (eta - mtcars$mpg[rows]) / (1 - q))
}, quadratic = V, outputs = "gradient")
```

The fourth positional argument is present only when V is supplied. In
weighted regression, q is the unweighted form, so multiply by the
observation weight for a weighted hat value. Use the observation weights
appropriate to V. A native callback can use `xtx_tile_evaluator()`
from the installed `xtx_tiles.h`. The [C example](smoke.c) uses q to
construct both derivatives and discards it after the tile.

Dense designs reuse the packed panel for X, compute a temporary panel
XV, and take rowwise inner products before scaling X for the Gram.
Supported factor layouts use the existing sparse entry representation.
Other layouts use a separate call to `quadratic_diagonal()`. Only the
fallback or a request for `outputs = "quadratic"` needs all n results at
once. A built-in row kernel requires the quadratic output since it
cannot use q in its loss.

[Single-thread timings](quadratic.csv) are medians of nine interleaved
evaluations with 100,000 rows, a prepared plan and a Gaussian kernel.
Both paths return value, gradient, information and the full quadratic
vector. These results do not measure the overhead of an R callback.

| Input | Columns | Separate ms | Fused ms |
|---|---:|---:|---:|
| Numeric matrix | 30 | 37.68 | 13.58 |
| Numeric XtX design | 30 | 16.04 | 13.45 |
| Group slopes | 200 | 7.69 | 6.74 |

Keep BLAS single-threaded for this experiment. In a diagnostic run with
four OpenMP threads confined to one CPU the small dense matrix products
took over a second per evaluation. Thread contention can erase the gain.

## Thread reproducibility

The [thread comparison](native.csv) found rounding differences across
worker counts in the production reducer. The maximum absolute change
in information was 2.19e-11. Fix the thread count when comparing runs.

A prototype split the output into disjoint tiles to keep the order of
additions fixed. It saved three Gram copies with four workers and helped
the widest case, but slowed the 30-column case. Fixing the row partitions
also gave reproducible results, at the cost of multiple Grams even with
one worker. Both experiments excluded panel preparation. We kept the
existing scheduler.

## Reproduction

Run in this directory on Linux with OpenMP and the updated XtX installed.
The CPU affinity arguments reflect the benchmark host.

```sh
export OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1 taskset -c 5 Rscript quadratic.R
PKG_CPPFLAGS="-I$(Rscript -e 'cat(system.file("include", package="XtX"))')" R CMD SHLIB smoke.c
OMP_NUM_THREADS=4 Rscript smoke.R
OMP_NUM_THREADS=4 taskset -c 0-3 Rscript native.R
```
