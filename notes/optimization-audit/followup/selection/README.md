# Selected Gram products after extending the rectangular kernel

**Keep the 16× storage guard for general designs for now. Try replacing the numeric choice with a single packed selected product.** The two existing routes still trade places on expensive requests. The packed prototype in this directory changes the algorithm before attempting to remove a threshold.

## Existing routes

The C selector in [rows.c](../../../../c/src/rows.c) computes requested columns directly when 16 × left width × right width ≤ parent product entries. Otherwise a compatible design can form the entire parent Gram and gather. The full temporary then holds less than 16 times the requested entries, per group when grouped. There is no absolute size cap. Always forming the full product can be infeasible. An 8 × 8 request from a 50,000-column parent would need a 20 GB full matrix to return 512 bytes.

[Paired timings](results.csv) on the latest direct kernel give the following one-worker medians in milliseconds. All ordinary rows below have 65,536 observations and 128 parent columns. The grouped case has 32,768 rows and four groups.

| Design | Request | Direct | Full + gather | Current |
|---|---|---:|---:|---|
| Numeric | 32 × 32 symmetric | 7.86 | 25.60 | Direct |
| Numeric | 32 × 32 disjoint | 16.53 | 23.47 | Direct |
| Numeric | 8 × 128 | 29.78 | 23.47 | Direct |
| Numeric | 128 × 8 | 22.42 | 23.30 | Direct |
| Mixed weighted | 32 × 32 numeric side | 15.31 | 7.97 | Direct |
| Mixed weighted | 32 × 32 indicator side | 3.11 | 7.01 | Direct |
| Numeric grouped | 33 × 33 symmetric | 10.04 | 44.43 | Full |

A particularly costly case for always direct was a logical design with 32,768 rows, two requested workers and 9 × 128 selected columns. This took 91.67 ms direct versus 24.12 ms full. The reverse orientation took 82.22 versus 24.58 ms. Logical predictors in this R design use factor terms. They do not enter the plain numeric loop.

[Policy scores](policies.csv) give each case one vote in the summed elapsed time. Moving to 32× saved just 63 ms on this boundary-heavy grid while doubling allowable relative storage. The hindsight choice uses the same timings for selection and evaluation, so its advantage is optimistic.

| Policy | Sum of 350 medians (ms) | Largest loss to faster route (ms) |
|---|---:|---:|
| Direct for every request | 4,616 | 67.55 |
| Full for every request | 4,400 | 40.82 |
| 8× | 4,474 | 67.55 |
| 16× | 4,214 | 64.62 |
| 32× | 4,151 | 40.82 |
| Faster of both in hindsight | 2,947 | 0 |

## Isolated C experiment

The [prototype](prototype.py) resolves numeric pointers as usual, copies only the requested columns into panels of up to BLOCK (2,048) rows and calls DSYRK for an unweighted symmetric product or DGEMM otherwise. It weights the left panel and retains the ordinary worker and partial accumulation machinery. Scratch for packed panels is 8 × BLOCK × (left + right widths) bytes per worker, or just the left panel for DSYRK. At 8 × 128 this is 2.125 MiB per worker in addition to existing scratch, larger than a 128 × 128 full result. The experiment tests arithmetic and locality, with no claim of lower peak memory.

In a separate [three-route run](probe.csv), packing beat the current 16× decision on **148 of 150** ungrouped numeric or integer cases and both alternatives on 147. The two losses were 8 × 8 requests from the smallest parent, 2,048 rows and 32 columns. The worst was 0.079 ms. [Summed medians](probe-summary.csv) fell from 2,326 to 725 ms, with gains on all 40 strips and all 22 weighted cases. With one requested worker the sum went from 1,178 to 377 ms and with two from 1,148 to 348 ms. Here are examples from that experiment at 65,536 rows, 128 columns and one requested worker.

| Request | Direct rows (ms) | Full + gather (ms) | Packed (ms) |
|---|---:|---:|---:|
| 8 × 128 | 41.47 | 36.23 | 10.14 |
| 128 × 8 | 32.66 | 34.81 | 11.56 |
| 32 × 32 symmetric | 12.94 | 37.99 | 4.44 |
| 64 × 64 symmetric | 33.00 | 36.29 | 11.23 |
| 8 × 128 weighted | 36.25 | 44.50 | 9.11 |

**Do not apply this patch to production.** These are finite, modest-magnitude, ungrouped synthetic inputs, with no row index. The experiment explicitly restricts widths to 256 and bypasses exceptional-value guards. It makes no claim of bitwise equivalence. A production version should share existing BLAS panel limits and interruptible tiling, preserve exceptional weights and NA/NaN semantics, and check numerical error under cancellation. Validate very wide panels, thin selections, noncontiguous rows, multiple BLAS backends and worker oversubscription before deciding whether it can replace the direct numeric path. For general designs the expensive logical and mixed cases call for different work on handling projected factor terms.

## Method and replay

Both runs use internal R calls to exercise the shared C routes. They include host preparation, row partitioning for grouped full products and extraction. Design construction, dense reference generation and the selector itself are outside timing. The isolated [build](../../thresholds/selection/build.sh) bypasses only the grouped selector to force that route. It preserves the actual selector for scoring. The [workload](compare.R) checks ordinary and grouped eligibility on these valid inputs.

The first run covers 19 designs, 2,048–131,072 rows and 32–512 columns, including mixed, logical, integer, factor interaction and numeric inputs. It adds both strip orientations, disjoint and repeated selectors to the [earlier study](../../thresholds/selection/README.md). Each request has five paired calls per route with alternating order and a randomized start. The second run covers the numeric and integer subset and randomly reorders all three methods on each of five passes. An environment switch enables packing in the experimental build. All routes are warmed and validated against dense references. The maximum absolute error divided by max(1, absolute reference value) was 2.50 × 10⁻¹² across both experiments. [Original batches](batches.csv) and [prototype batches](probeBatches.csv) give milliseconds per call. [Policy scoring](score.R) and [probe summary](probe-summary.R) weight each case equally.

The host was an AMD Ryzen AI 7 PRO 450 running R 4.5.3 on NixOS. XtX and OpenMP requested one or two workers in separate processes, with OPENBLAS_NUM_THREADS=1. Actual counts depend on kernel and BLAS behavior. Affinity was CPUs 2 and 3. Other tasks shared resources including possible SMT siblings. Baseline times differed noticeably across experiments. Use comparisons within each run only. These measurements include no peak RSS or separate Python host timings.

Run from this directory with synchronized sources. Initial rows.c MD5 was a2d091853cc654227d4c8ef11dfde7de. Use an absolute scratch path. The [second script](probe.sh) patches only the newly copied R sources and installs to a separate scratch library.

```sh
work=$(mktemp -d)
taskset -c 2,3 sh run.sh "$work"
taskset -c 2,3 sh probe.sh "$work"
```
