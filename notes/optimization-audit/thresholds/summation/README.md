# How often should grouped sums merge partial totals?

The parameter `XTX_SUM_INTERVAL` sets the target number of elementary updates per cell between full accumulator merges. It controls **both the amount of extra work and where rounding occurs**. At 128 updates per cell the nominal merge count is about 0.78% of the input updates. That fraction omits the cost of reading, writing and clearing the whole table and checking for the next merge.

## Decision

**Keep the second level. Treat 128 as a cost policy with no demonstrated optimum.** Removing two-level summation lost the entire residual of 4,999,998 when unit weights appeared between 2⁵⁴ and −2⁵⁴. The current policy missed 2,046 units. Repeating 0.1 five million times gave absolute error 4.46 × 10⁻⁵ without merging and 2.66 × 10⁻⁸ with the current policy. All four numeric targets use the same 2,048-row floor here, so neither result specifically supports 128.

Each timing ratio below is the median across ten shapes of the per-shape time divided by the time at 128. Error columns are worst per-cell errors over those shapes for repeated 0.1, in units of epsilon times the sum of magnitudes. Lower is better. The positive-weight timings and the accuracy tests use different inputs.

| Policy | Group time | Group error | Weighted crosstab time | Crosstab error |
|---|---:|---:|---:|---:|
| No merging | 0.993 | 401,805 | 0.968 | 401,805 |
| Every block | 1.157 | 240 | 1.005 | 240 |
| 16 | 1.009 | 9,641 | 1.002 | 1,039 |
| 64 | 1.005 | 38,565 | 1.002 | 3,922 |
| 128 | 1.000 | 46,374 | 1.000 | 9,821 |
| 512 | 0.995 | 46,374 | 0.999 | 38,565 |
| Square root | 1.008 | 6,925 | 1.000 | 2,464 |
| 128 with countdown | 0.998 | 46,374 | 0.998 | 9,821 |

### What changes the decision

* **Skew defeats the average.** With 1,048,576 rows and 8,192 groups, target 128 requests exactly 1,048,576 rows per chunk. The grouped sum never merges, even when almost 90% of rows go to one cell. Its worst repeated-decimal error was 46,374 scaled units. At 1,048,577 rows the balanced test allocated a second accumulator for a final chunk of just one row. A whole extra table can buy almost no accuracy at that boundary.
* **Order matters even with balanced counts.** For 257 cells and target 128, shuffling gave a peak decimal error of 12.8 scaled units. Clustering the same counts gave 268. In the cancellation test, contiguous runs lost 227 of 257 nonzero residuals in the grouped sum. The square-root rule lost 201. Two-level summation is no guarantee of cancellation resistance.
* **More merges can hurt.** With 65,536 groups, flushing every block took 5.83 ms versus 0.77 ms at target 128, and the peak decimal error rose from 0.625 to 1.88 scaled units. In the 5-million-row cancellation example, the square-root rule missed 4,094 units in the grouped sum. The late-pair test with 257 skewed cells had worst absolute error 2 without merging and 4 at 128 despite condition-aware errors below one epsilon.
* **The interval check has its own cost.** For 257 shuffled columns in one crosstab row, replacing the integer remainder by a countdown preserved every output bit and took 1.02 ms versus 1.51 ms. With 65,536 columns and no merges, the same builds took 6.78 ms versus 5.63 ms. The two loops have similar median timings across shapes. These are small local differences in absolute time.

The strongest alternatives for further comparison are 16 and the square-root rule. Across shapes, the peak scaled errors for ordinary positive weights in grouped sums were 21.9 at 16, 17.9 for square root and 104.2 at 128. For centered signed weights they were 1.69, 1.04 and 1.70. The square-root rule uses an extra accumulator even for many low-occupancy cases, and at very large row counts it can lengthen intervals. A global change would also alter summation order and memory use for structured products and derivatives. Test those separately before changing the shared constant.

## What runs

* For a single column and one worker, `xtx_group_sum` in [groups.c](../../../../c/src/groups.c) calls [xtx_sums_init](../../../../c/src/rows.c). With G groups and target T, the interval in rows is 2,048 × max(1, ceil(TG / 2,048)). If the worker has at most this many rows, it allocates no second accumulator. Otherwise it adds one G-double array to scratch.
* Weighted `xtx_crosstab_fill` uses max(2,048, T × occupied cells in this outer group). Each outer group uses its own number of rows. The crosstab plan already reserves scratch for sufficiently long rows before seeing the weights. The plan and count pass are excluded from timings.
* A merge adds each cell to its running total, clears the partial sum, and resumes in row order. Average occupancy is a poor proxy for the largest number of consecutive additions to any one cell. Skew and sorted input both matter.

[Results for every case](results.csv) include seven summation policies and a control with the production interval and a cheaper check for the merge boundary. **off** skips the second level. **block** flushes every 2,048 rows. **16**, **64**, **128** and **512** vary the update target. **sqrt** uses √(rows × cells) rounded up to a whole block for group sums or a whole row for crosstabs, keeping the minimum of one block. For balanced data this approximately equalizes updates per cell within a chunk and number of chunks. **counter** replaces the crosstab loop's remainder check with a countdown at the same 128 interval. The grouped kernel is unchanged in that build.

## Reading the measurements

Every case uses the same double inputs for both kernels. The group code flattens the two crosstab keys. Each cell occurs at least once, and the harness checks the sorted column indices. Balanced data shuffle cyclic codes. Clustered data visit each cell in a contiguous run. Skew data retain a complete first cycle, then assign about nine out of ten subsequent rows to the first cell before shuffling. Weight patterns are indexed within each cell for the two cancellation tests.

| Weights | Construction |
|---|---|
| decimal | The nearest binary64 value to 0.1, repeated |
| positive | Random positive significands with exponents from −8 to 8 |
| signed | Centered random dyadic values with 52 fractional bits |
| cancel | 2⁵⁴, then unit weights, then −2⁵⁴ |
| late_pair | Unit weights followed by 2⁵⁴ and −2⁵⁴ |

Singletons in the last two patterns receive a unit weight. Reference sums and absolute input masses use GCC binary128. For these generated data, the largest binary span of an input set plus the 23 bits needed for 5 million repeated terms fits in 113 bits. This makes references exact for the represented inputs, independently of row order.

* **max_abs** is the largest absolute error across cells.
* **max_scaled_eps** is the largest absolute error divided by that cell's sum of absolute weights and by binary64 epsilon (2⁻⁵²). This accounts for cancellation. A small value can coexist with losing an entire small residual.
* **max_rel** is the largest relative error for cells with nonzero reference sums. Each maximum is taken separately.
* **misrounded** counts cells differing from the correctly rounded binary64 reference. **lost** counts nonzero references returned as zero.
* **median_ms** times positive weights only. Times include validation, output clearing and temporary allocation for group sums. Crosstabs time the fill, including sorting. Each kernel and shape has one warmup followed by eight rounds rotating the build order. The harness verifies identical output bytes between 128 and counter for all weights and shapes.

## Reproduction

From the repository root on Linux with GCC and Python 3, run

```sh
taskset -c 4,5,12,13 python3 notes/optimization-audit/thresholds/summation/run.py
```

Choose available CPUs on other machines. [run.py](run.py) builds temporary shared libraries using the current canonical source and writes results.csv here. [kernels.c](kernels.c) supplies a minimal host allocator, and [study.c](study.c) generates and validates inputs and times the kernels. This run used GCC 15.2.0, -O3, OpenMP, floating-point contraction disabled, one requested worker, and an AMD Ryzen AI 7 PRO 450. Other tests may run on separate core partitions sharing memory bandwidth. This is a local single-worker comparison. It does not establish the best target for BLAS-backed kernels, multiple workers or different cache hierarchies.

The runner prints SHA-256 identifiers for the three input files. This run used the working tree with the following contents.

| Source | SHA-256 |
|---|---|
| xtx_core.h | `f89446bf2801eea148682f3fb0294454867c9e3922cad469b0ce08f580c718a7` |
| groups.c | `898bfbd6bad63d37c73f48579b181097402665c31289f704d97007186861be06` |
| rows.c | `f9f5b3980e62f3cf35408ed03673772c896f87c10f488a0fb22961a26e8afbbd` |
