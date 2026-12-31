# 18xk ordinary R row programs

The [prototype](ordinary-rows.patch) applies to 59d5eb00 with the shared C vector and row_scale changes. The [integration patch](with-host-leaf.patch) adapts the same change to the concurrent host leaf optimization. Apply only one patch. A deferred response must never count as a leaf.

The matrix keeps its host value for multiplication and uses its existing design identity on the planning edge. The compiler accepts scaling by a length-n vector. R does not broadcast n × 1 and n × p arrays with p > 1. Such cases retain their usual nonconformability error. Live weighted matrices, duplicate aliases sharing a register, and ambiguous label inheritance can decline to host evaluation. A streamed prediction covariance still requires a matrix in the middle.

[Checks](test.R) compare eager evaluation and captured ordinary doubles in separate environments. All 272 comparisons passed, including labels, singleton dimensions, n = p, live intermediates, mutation, signed and nonfinite weights, loss sums, invalid recycling, warnings, and errors after stripping the wrapper's operation prefix. 38 used a single accepted rows program. This experiment does not establish bitwise agreement. In particular the positive-weight kernel can round differently when using square-root scaling.

## Benchmark

[Baseline](baseline.csv) and [candidate](candidate.csv) use separate isolated installs. Medians of seven shuffled method timings per setting, milliseconds including capture. Fit uses four Newton updates with the same R solve call. Memory is the largest individual Rprofmem allocation in KiB. Native workspace is excluded. The script checks each single update against eager values before timing. Fit timings alone do not verify convergence. Other experiments ran on the same machine. Small differences warrant replication because builds ran sequentially and the eager control varied.

| Shape | XtX worker setting | Ordinary block before → after | Four updates before → after |
|---|---:|---:|---:|
| 1,000 × 8 | 1 | 0.42 → 0.79 | 1.75 → 3.99 |
| 100,000 × 8 | 1 | 4.31 → 3.64 | 18.95 → 13.27 |
| 20,000 × 128 | 1 | 21.10 → 14.41 | 89.74 → 57.75 |
| 20,000 × 128 | 4 | 18.25 → 14.32 | 73.40 → 46.15 |
| 4,000 × 512 | 4 | 37.05 → 20.58 | 156.22 → 102.52 |

At 20,000 × 128 with one worker the largest allocation fell from 20,000 to 512 KiB. Single projections without reductions regressed by 0.2–1.3 ms in this prototype. Verify these again after integrating the separate host leaf changes. No shape thresholds were introduced.

## Replay

Run from this directory against each installed package in turn. On this OpenMP OpenBLAS system the library default initializes at process launch. After loading XtX the timing script sets the runtime environment variable to four so XtX can explicitly request workers. It checks the XtX cap. The reported worker count is a setting, not a measurement of actual concurrent threads.

```sh
export R_LIBS=/path/to/isolated/lib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
taskset -c 0-3 Rscript test.R
taskset -c 0-3 Rscript bench.R
```
