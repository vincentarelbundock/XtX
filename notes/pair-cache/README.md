# Reweighting a sparse Gram operator

For additive designs using a sparse Gram matrix, prepare the design once
and reuse it while the weights change.

```r
P <- design_prepare(X)
A <- gram_operator(P, weights = w)
B <- gram_operator(P, weights = new_weights)
```

The first call records the observed level pairs, the distinct basis
products for each grouping and the index of each moment in the sparse
triangle. Reweighting updates only numerical moments. Zero weights
leave the pattern intact. A and B can coexist with different weights.

## Measurements

Each case has 100,000 observations and three factors. Each timing is
the median of seven repetitions with one thread on CPU 4. Cold timings
include preparation and one operator construction, starting from a
compiled design. Warm timings measure a batch of seven different
weights on the same prepared plan, divided by seven. The historical weak mobility timings also include building the
experimental Schur operator, which has since been removed.

| Case | Columns | Cold before / after (ms) | Warm before / after (ms) | Warm speedup | Allocated before / after (MB) |
|---|---:|---:|---:|---:|---:|
| Additive | 298 | 7.28 / 8.95 | 5.09 / 1.83 | 2.8x | 5.77 / 1.28 |
| Varying slopes | 476 | 15.10 / 12.62 | 12.30 / 2.47 | 5.0x | 15.70 / 2.46 |
| Polynomial slopes | 534 | 24.91 / 14.74 | 21.01 / 4.38 | 4.8x | 23.54 / 2.91 |
| Weak mobility | 898 | 24.90 / 21.30 | 21.20 / 8.54 | 2.5x | 27.96 / 12.09 |

The first additive call took longer in this run. All four cases traded
retained storage for less work on subsequent updates. The pattern
increased serialized cache size by 0.48 to 2.58 MB. Per pair of factors,
the map uses one integer per possible level pair or per observation,
whichever is smaller. This storage is in addition to the sparse pattern.
Allocated bytes come from Rprofmem over the warm batch, per update.
Serialized sizes and allocations measure different costs. Neither is a
measurement of peak process memory.

The [benchmark script](benchmark.R) now measures the standard operator in all cases.
The original [before](before.csv) and [after](after.csv) results are archived.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4 Rscript benchmark.R results.csv
```
