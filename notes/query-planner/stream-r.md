# Streaming a private prediction product in R

The [benchmark](stream-r.R) compares two plans within one R build. Both compute the diagonal of the prediction covariance. One also returns the left product to force its materialization. The comparison includes graph capture, output collection and the cost of retaining this extra value. It does not measure an isolated kernel speedup.

The first R prototype reconstructed the coefficient tables for every mixed block. In a 4,000 by 512 mixed example that made streaming slower than retaining the product. The new shared C implementation prepares the same term tables as an ordinary multiplication once. Each worker writes its own row panel, contracts matching design entries in column order and reuses the panel. The stored-product path uses the same multiplication loop. Dense double designs under the default R matrix arithmetic use the existing tiled dense quadratic kernel, which multiplies by V as supplied. No symmetry of V is assumed.

## Measurements

Each timing is the median of seven batches of three calls. Pair order was randomized. The measurements used one BLAS thread, passive OpenMP waiting and CPU affinity 0–3. The [tall results](stream-r.csv) include 16 and 64 predictors. The [wide results](stream-r-wide.csv) use 512 predictors.

| Design | Workers | Retained ms | Streamed ms | Largest retained allocation MB | Largest streamed allocation MB |
|---|---:|---:|---:|---:|---:|
| Dense 100003 × 64 | 1 | 78 | 18 | 51.20 | 0.80 |
| Dense 100003 × 64 | 4 | 83 | 11.33 | 51.20 | 0.80 |
| Mixed 100003 × 64 | 1 | 70 | 12.33 | 51.20 | 1.05 |
| Mixed 100003 × 64 | 4 | 67.67 | 6.67 | 51.20 | 4.19 |
| Mixed 4000 × 512 | 1 | 14.33 | 5.33 | 16.38 | 2.10 |
| Mixed 4000 × 512 | 4 | 13 | 4.33 | 16.38 | 8.39 |

Rprofmem reports the largest individual R allocation. Concurrent allocations, external libraries and peak process RSS are separate quantities. Worker scratch increases with concurrency. Coefficient tables can also be large on designs with many factor levels. The largest absolute difference across runs was 2.28e-13 or less. Floating point accumulation can vary by BLAS and panel size.

When the left product is requested or already computed, the planner keeps it. A declined streaming job can still use the earlier diagonal contraction. Inputs outside both paths can require the original square product. See the [regression tests](../../r/inst/tinytest/test_graph_contraction.R) for examples including asymmetric matrices, cancellation, inverse results, unavailable shapes and a second request within a block.

Run from the repository root after installing the current R package.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE taskset -c 0-3 Rscript notes/query-planner/stream-r.R
```
