# Downstream native reductions

Use the installed `xtx_tiles.h` for a custom loss with a scalar predictor.
The [example](loss.c) computes pseudo-Huber loss, gradient and information
in XtX's existing evaluator. The context supplies the response. The callback
indexes that response from the tile's zero-based row offset within the batch.
It calls no R functions and retains no tile pointers. An R function invokes
the evaluator once per batch, so it works with the ordinary reducer.

For a package, declare XtX in LinkingTo and load its namespace before
looking up the callable. Validate all inputs before entering C. The example
uses generated finite data. A NULL result means the layout is unsupported.
The [R wrapper](bench.R) falls back to design_eval() with an R loss.

## Results

200,000 observations, one thread, median elapsed milliseconds over seven
randomized repetitions of three evaluations. Value, gradient and information
agree with the R implementation within all.equal tolerance 1e-9. The
single-batch measurement starts from an in-memory design. The smaller
batches include reading data frames and rebuilding designs. Both paths
use design_reduce() and the same additive output. The compiled path
bypasses some R validation and preparation, so the difference includes
more than callback dispatch. XtX was installed without R byte compilation.

| Design | Batch rows | R loss | Native loss |
|---|---:|---:|---:|
| x + z | 200,000 | 6.7 | 2.3 |
| x + z | 20,000 | 13.3 | 9.3 |
| x + z | 2,000 | 34.7 | 17.3 |
| x * g | 200,000 | 5.7 | 1.7 |
| x * g | 20,000 | 13.3 | 8.7 |
| x * g | 2,000 | 39.3 | 16.0 |

## Mixed index-coded designs

The original evaluator accepted the 20-level interaction above. It returned
NULL when asked for full information on `~ x * g + z` or `~ g + x`. The
shared kernel now gathers each row's active columns in model order and
accumulates their upper triangle. It reuses the existing predictor and
callback. No public interface changes. Dense contrast rows and unsupported
interactions still require a fallback.

[mixed.R](mixed.R) checks the native return value and compares each
result with the ordinary design products. Single-thread medians in ms
for 200,000 rows, five repetitions of three evaluations, two separate
processes. The custom example uses the R callback when the native
interface returns NULL. The built-in Gaussian uses design_eval() in
both versions. Each evaluation requests value, gradient and information.

| Formula | Gaussian before | Gaussian after | Custom before | Custom after |
|---|---:|---:|---:|---:|
| g + x | 6.3 | 3.0 | 8.7 | 3.7 |
| x * g + z | 7.3 | 4.7 | 9.3 | 5.0 |
| g + h + x | 9.0 | 4.3 | 11.7 | 4.7 |
| g + M | 13.7 | 14.7 | 15.7 | 15.0 |

The custom callable accepted all four designs after the change. The
matrix M has twelve dense columns. Each added dense column increases the
number of active pairs per row. The built-in Gaussian and the R callback
both slowed on this case in this run. Raw measurements for all three
methods are in [before.csv](before.csv) and [after.csv](after.csv).
The compiled custom example is a kernel timing on known finite data.

## Is a second C interface worthwhile?

[overhead.R](overhead.R) times a single already constructed numeric design
per call, with the same compiled loss. Median microseconds per call across
nine interleaved trials follow. The custom state has one batch, so its
merge function is never called. This isolates wrapper and validation costs
from reading rows or merging multiple batches.

| Rows | Direct .Call | Custom state | Default addition |
|---|---:|---:|---:|
| 2,000 | 70 | 129 | 141 |
| 20,000 | 400 | 460 | 460 |
| 200,000 | 3,000 | 3,000 | 3,100 |

These timings ran alongside tests and have limited timer resolution.
At 2,000 rows wrapper cost matters. At 200,000 rows it was small.
A new C interface would need a concrete use case beyond predictor losses.
The existing callback has read-only context and fixed outputs. It cannot
safely build arbitrary per-worker state. A downstream package can already
use .Call to construct a state per batch and a second .Call in merge to
combine states without exposing private XtX structures. If a future
consumer needs direct design entries for an arbitrary statistic, first
measure this approach against a prototype with worker-local state and
deterministic combination. Avoid adding another ABI until then.

## Reproduce

Copy loss.c, bench.R, mixed.R and overhead.R to a temporary directory. With XtX
installed and CPU 4 available on Linux, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PKG_CPPFLAGS="-I$(Rscript -e 'cat(system.file("include", package="XtX"))')" R CMD SHLIB loss.c
taskset -c 4 Rscript bench.R
taskset -c 4 Rscript overhead.R
# Run with the original and updated libraries, changing the output name.
taskset -c 4 Rscript mixed.R after.csv
```
