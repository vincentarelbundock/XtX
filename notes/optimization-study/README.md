# XtX optimization experiments

The [SQL generation review](sql-review/README.md) includes failure cases for both hosts, the shared planner changes and query benchmarks.

See the [product and preparation audit](architecture/README.md) for the graph migration and measurements.

See [stable logistic derivatives](tiles/stable.md) for the comparison with the previous built-in loss.

See [tiled graph measurements](tiles/results.md) for local weighted products and memory use.

See [explicit compression, sparse products and SQL generation](explicit/README.md) for the latest measurements and the fastglm assessment.

See [grouped statistics and transformations](groups/README.md) for the five grouping improvements and their benchmarks.

See [estimator operations and execution plans](estimators.md) for the follow-up implementation and measurements.

See [integrated measurements](ols/implementation.md) for the implemented optimizations. The experiments below describe the original prototypes.

Measured at commit `a39554c`. The six workers developed prototypes in parallel and serialized the main timings with a shared file lock. Results are medians in milliseconds. Each comparison uses the same data for both arms. Absolute times across experiments vary with driver, process and machine load. The estimates overlap and should not be added.

## Which changes to try first

| Priority | Independent comparison | Baseline → prototype | Recommendation |
|---|---|---:|---|
| 1 | Six requested moments, 10M rows, DuckDB SQL | 65 → 35 | Canonicalize squares and share reductions before SQL generation. |
| 2 | Return 100k score rows and their Gram, 2M observations | 112 → 77 | Compute the Gram locally from the scores already requested. Keep the Gram alone in SQL (43 ms). |
| 3 | HC1, 10M integer predictors, SQL | 48.8 → 20.8 | Prove safe bounds for pairwise predictor products. For bounded decimals the saving was 19%. |
| 4 | R numeric design through fit, 10M rows | 52 → 47 | Defer sample and count when shape and schema permit it. Five statements fall to two, one for schema and one for data. |
| 5 | Twelve two-way sweeps, 1M observations, DuckDB | 259 → 244 | Project only live columns in chained CTEs. Reserve temporary storage for memory pressure. |
| 6 | PostgreSQL within Gram, 100k rows and 50k groups | 57.0 → 31.9 | Compare a window plan with a join when there are many groups. Retain the join for the tested DuckDB workloads. |

These priorities favor small, general changes with a clear correctness test. For a network connection the construction work may rank higher. Statement counts do not measure actual network round trips or source scans.

## Does this close the dbreg gap?

Run `OPENBLAS_NUM_THREADS=1 Rscript notes/optimization-study/ols/ols.R` from the repository root. The script uses the dbreg benchmark's fit, rank checks and covariance code and compares coefficients and covariance matrices on the same complete 10M-row table. DuckDB 2.0.0, eight threads, one warmup then eight randomized rounds.

| R fit | Median ms |
|---|---:|
| Current XtX augmented Gram | 55.0 |
| Same Gram with prebuilt design | 47.5 |
| Specialized SQL with fresh design | 45.0 |
| Specialized SQL with prebuilt design | 38.0 |
| Prebuilt design and assumed finite data | 35.5 |
| dbreg moments | 39.0 |

The 38 ms arm excludes building the design and uses hand-written SQL for a fixed formula. The prototype checks the response and rejects missing values. It is a target for repeated fits. It does not demonstrate a first-fit win over dbreg. The finite-only arm is an unsafe control for arbitrary input. This benchmark already uses an augmented Gram, so the six-expression speedup in the first table does not apply to it.

## What the individual tests establish

1. **Algebra.** In [algebra](algebra/README.md), the current single SQL statement requests 18 aggregate slots. Replacing power by multiplication took 51 ms, sharing sums and counts took 42 ms, and retaining just 10 moments plus separate NULL and NaN indicators took 35 ms. The emitted expression wraps a column cast in parentheses, so the current literal square pattern misses it. Use typed expressions and identical row sets, weights and missing-data rules. Preserve multiplication order for weighted moments (110 → 94 ms). The edge tests cover eight special values.
2. **Construction.** [Construction](construction/README.md) also tested Python, where complete data took 21.1 → 20.3 ms. With every seventeenth predictor missing, R took 78 → 64 ms and Python 47.5 → 41.3 ms. Keep shape unknown until the first reduction or dimension request. Handle empty designs, factors and data-dependent transforms explicitly. The benchmark's placeholder cardinality is only for timing.
3. **Guarantees.** [Range experiments](guarantees/README.md) found little benefit from removing NULL counts alone. An optional range test added to the first scan reduced combined SQL time for two DOUBLE scans from 46 to 40 ms. Only reuse it on the same rows and snapshot. Finite inputs can still overflow or underflow when multiplied. Retain the guarded path when a proof fails.
4. **Groups.** In `groups/`, run `Rscript capture.R`, `Rscript bench.R`, then `Rscript both.R`. A one-pass grouped population covariance times group size reduced within-Gram time from 28 to 15 ms for 2k groups, but took 90 vs 88 ms for 100k. Raw second-moment subtraction gave 1280 for a cross-term near 1.501 after a large shift. Avoid that shortcut. The scores-plus-Gram result is an end-to-end XtX experiment on an existing design.
5. **Materialization.** [Iteration tests](materialization/README.md) show rolling temp tables took 378 ms and 47 statements versus 259 ms and one statement with CTEs, but reduced peak engine buffers from 641 to 138 MB. Under a 256 MB cap, checkpointing every two sweeps reduced peak spill from 347 to 11 MB at a 19% wall-time cost. These are engine metrics, not process RSS.
6. **Backend choice.** [Plan comparison](backends/README.md) used a single thread and complete data. At 5k groups, the grouped join won on all three engines. At 50k groups, windows won on PostgreSQL and SQLite, while DuckDB still favored the join. Validate group skew, width, indexing and missing values before choosing thresholds. Spark and BigQuery were not measured. Compare shuffle and billed bytes respectively on representative deployments.

Each subdirectory contains its own scripts and measured outputs. Use installed R and Python builds of XtX from this revision. Run each experiment from its subdirectory except the end-to-end OLS comparison. Run in a scratch copy to retain the original logs. SQL experiments exclude model setup unless specified. The R and Python DuckDB versions were 2.0.0 and 2.0.1 respectively.
