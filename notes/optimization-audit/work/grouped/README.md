# In-memory grouped sums

## Decisions

* [Grouped accumulation](../../../../c/src/gsum.c) used to accept any number of uncontracted tables when the width Q was at most twice p + 1, and otherwise check each table against 256 MiB. Q counts the weight and each combination of levels and numeric products. p is the design width. The check now charges Q × sum(G) simultaneous doubles. The allowance is the larger of the existing reduction scratch budget and (p + 1) × max(G). This measures a single output-sized row-route buffer plus weight column. It removes the arbitrary factor of two and catches simultaneous tables. This is a storage policy. It does not attempt to predict CPU time.
* In the [earlier RSS experiment](../../followup/planner/README.md), two 256 MiB tables for 61 sparse contrasts raised peak RSS by 760 MiB versus 372 MiB via rows. The new rule declines that pair. A single 127-level treatment design with Q = 128 and p = 127 still qualifies even above the absolute budget. A many-term design with several dropped columns can now fall back earlier. Worker buffers are bounded independently. Partial totals, host allocations and returned results are extra, so the budget is not a peak memory bound. The raw tables remain part of the host-facing interface.
* Weighted accumulation reads the input in place. Unit weights share a single immutable block. The previous code copied every block for each worker even though the weights are read-only. Scalar numeric, simple factor and general interaction paths still avoid forming products where inputs already supply the necessary values.
* [Contraction](../../../../c/src/contract.c) now visits levels in ascending order, using sparse rows of the combined contrast. A zero group moment requires no contrast arithmetic when all coefficients are finite. This avoids choosing a dense or sparse route from estimated occupancy. In each numeric product at most n distinct group-level cells can be populated. The old column traversal evaluated every nonzero coefficient in every group. The new code still scans the moments and writes all outputs. A contiguous group panel avoids repeated updates to widely spaced output columns. Scratch for one term is released before building the next.
* A pure panel implementation [regressed on selectors](panel-only.csv), including 90.6 versus 69.8 ms on treatment at 76,800 groups. A direct gather handles terms where every output has exactly one unit source, including numeric terms. Repeated columns, empty columns or other coefficients use the accumulation path. The decision follows the algebra of the contrast and has no density threshold.
* The factor product and level addition orders are preserved. Non-finite contrast products disable zero skipping. Accumulation from positive zero can change the sign of an exact zero. A switch to the row route may change rounding through different addition order. SQL and remote execution were not exercised. Shared contraction also serves callers that already have moments.

## Evidence

[Crossover measurements](crossover.csv) show why comparing nominal contraction and row operation counts alone would be premature. At 300,000 rows, 127 levels, 61 dense contrast columns and 2,400 groups, the old contraction already visited more entries than the dense row design. The old structured route took 17 ms versus 68 ms via rows with one worker.

[Contraction alone](contract.csv), medians of five calls in milliseconds, fixed inputs with 300,000 rows, 76,800 groups, one pinned CPU. Construction of the raw moments is excluded. The largest gain occurred where many cells were empty and the contrast had extensive support.

| Design | Before | After |
|---|---:|---:|
| Dense custom | 493.80 | 34.57 |
| Sparse custom | 15.03 | 16.24 |
| Treatment | 31.99 | 31.65 |
| Numeric | 0.36 | 0.45 |
| Mixed interactions | 12.67 | 14.73 |

The [before](before.csv) and [after](after.csv) sweeps include accumulation and contraction, median of three after warmup. They cover continuous, integer, logical, factor and interaction terms, one or two requested workers, and one or two simultaneous groupings. The largest scaled discrepancy against the independent row route across 44 final cases was 5.26e-16 or less. Dense custom contrasts at 76,800 groups went from 587 to 80 ms with one worker. Mixed interactions at the same size went from 71 to 111 ms. Timings are noisy on this busy machine and a few runs overlapped other tests. Small differences are inconclusive. The isolated contraction measurements suggest a real cost for revisiting the input by term in mixed designs.

## Reproduction

Use separately installed R packages from immediately before the grouped changes and after them. The pre-change tree already included the direct scalar numeric accumulation. Each build used the same remaining sources. No SQL environment is required.

```sh
export OPENBLAS_NUM_THREADS=1
R_LIBS="$before" taskset -c 1,9 Rscript crossover.R
R_LIBS="$before" taskset -c 1,9 Rscript probe.R
R_LIBS="$after" taskset -c 1,9 Rscript probe.R
R_LIBS="$after" taskset -c 1 Rscript contract.R final
R_LIBS="$before" taskset -c 1 Rscript contract.R baseline
```

The [regression tests](../../../../r/inst/tinytest/test_grouped_moments.R) check memory policy without allocating huge buffers, compare against dense rowsum, and include cancellation, empty groups, zero columns, multiple numeric products, unit weights and signed weights. The grouped, cross-kernel and fixed-effect kernel files passed 23, 27 and 112 expectations respectively on the local build.
