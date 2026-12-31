# C optimization inventory

[Search and filter the shared C core](core.html) · [Download the source-ordered CSV](core.csv)

The register covers **275 decision families across all 15 sources and three headers under `c/`** at `52fa9a86`. Each entry gives the primary source, line references, decision, likely rationale, pitfalls and a proposed review. The R and Python bindings are separate appendices. Packaged copies are counted once.

For a portability review, start with **Timing heuristic** (34 entries) and **Compiler or CPU** (10). Then inspect **Parallel execution** (17) and **Resource budget** (25) for costs that scale with the machine or workload. The remaining entries cover structural shortcuts (103), numerical or semantic guards (49), allocation and reuse (30), and interrupt policy (7). Each entry has one primary category. A single decision can combine a tunable cutoff with a required guard.

Open the HTML file locally to filter by file, category, disposition and text. The inventory works offline. Links to individual source lines use the audited GitHub revision.

The [in-memory elimination study](work/README.md) adds a [65-entry inventory of avoidable work](work/inventory.md), six implementation reports, measurements and replay scripts.

The [previous elimination experiments](next/README.md) cover factor accumulation, grouping and hashing, rectangular products, packed numeric selections, and both planners. Two changes reached the shared C core.

The [revised Gram planner](followup/planner/adoption/README.md) now compares cell and pair representations. The report includes new iterative solves and the tradeoff when weights change frequently.

The [follow-up investigation](followup/README.md) tests the remaining in-memory C thresholds against the updated kernels, including alternatives to the planner and selected-product rules.

The [latest kernel experiments](products/README.md) cover direct rectangular products and shared factor grouping. They follow the threshold study and separate shared C changes from binding decisions.

## What survived the deletion pass

The **review result** in each register entry describes the current code. The rationale, risks, source locations and individual module reports describe the original code. The [baseline comparison](baseline.md) covers changes since 248adf33. The [initial cleanup](first-pass.md) records the intermediate state used for the before timings.

| Disposition | All families | Of the 34 timing heuristics |
|---|---:|---:|
| Changed | 123 | 27 |
| Retained | 143 | 2 |
| Benchmark | 9 | 5 |

A family can contain multiple branches. Changed includes simplification around a surviving constant. Benchmark identifies unchanged decisions that still need evidence. Neither count measures the number of thresholds deleted. The two retained timing entries cover vector-shaped GEMV dispatch for numerical agreement with R and a factor-pair feasibility check. All nine entries still marked Benchmark concern SQL, including five timing heuristics. Other categories and changed entries still contain heuristics.

Compared with 52fa9a86, the canonical core changed by **+1,645 / −1,904 lines** across 17 files. Including C bindings and headers once gives **+1,858 / −1,962**. The two package copies are synchronized. The Apple Accelerate header is unchanged.

### Final pass through the straightforward in-memory decisions

This pass removes 166 net lines from the shared core. Of the eleven outstanding in-memory entries, nine changed. Two policies stay in place. The half-thread default is documented in the R interface and has explicit overrides. The centering sample affects rare levels and numerical rank checks, and each of the two prototype matrices can already reach 16 million doubles. Neither policy has a demonstrated optimal cutoff.

* [Structured grouped sums](../../c/src/gsum.c) now add scalar numeric terms alongside the weight in the output. This removes four-column batching, auxiliary grouped arrays and their scatter pass. At 32 numeric columns and 50,000 groups without factors, the eliminated auxiliary array alone held 13.2 MB per worker, including counts. Workers still need their own partial output and may need second-level totals. Mixed terms can now flush partial sums at different rows, changing rounding.
* [Row enumeration](../../c/src/rows.c) uses the same factor code for one and multiple factors. The scalar numeric shortcut still avoids scanning the inputs twice. On 200,000 rows, the single-factor Gram took about 4 ms in both builds. A factor with two interacting numeric variables went from 13 to 15 ms.
* [Planning](../../c/src/plan.c) stops at the first equivalent full Gram when weights are valid. An artificial graph of 1,000 identical requests took about 0.033 ms instead of 6 ms. Searches for distinct requests can still be quadratic. [Cell planning](../../c/src/cells.c) keeps the work budget and drops a redundant clamp.
* [Tile scheduling](../../c/src/tiles.c) counts active columns and triangular updates. Expressions derive their batch length from stack space. [Structured products](../../c/src/structured.c) charge the actual dense rectangle and use one BLAS tile size in production and tests. A new 513-column test crosses that boundary. Interrupt polling charges each contraction vector.
* [Assembly](../../c/src/assemble.c) reuses prefix offsets during sparse fill. [Cholesky](../../c/src/chol.c) reads the original diagonal and defers pivot scratch. [Diagonal reductions](../../c/src/contract.c) skip scratch for direct columns and share weighted and ordinary factor scatter. A weighted factor interaction rose from 1.4 to 1.8 ms at 400,000 rows. Four-lane accumulation stays in place for numerical consistency.

[Grouped sum script](grouped.R) · [All 24 cases](grouped.csv). Each run uses the same reference file, 250,000 rows, random weights and one BLAS thread. Pass a path for the reference as the first script argument. The initial run writes it. Subsequent runs check the outputs at tolerance 1e−10. The table reports ranges of two medians of five calls per build, in before/after/after/before order. Zeros in the CSV indicate timer resolution.

| Numeric columns | Additional factor | Groups | Workers requested | Before (ms) | After (ms) |
|---:|---|---:|---:|---:|---:|
| 2 | Yes | 50,000 | 1 | 7 | 8 |
| 12 | No | 50,000 | 4 | 13–14 | 4–5 |
| 32 | No | 20 | 1 | 20 | 12–13 |
| 32 | No | 50,000 | 1 | 35–37 | 16 |
| 32 | Yes | 50,000 | 4 | 34–37 | 21–22 |

### In-memory scheduling and grouped products

This pass removes another 106 lines net from the shared core. SQL is unchanged.

* [Reduction scheduling](../../c/include/xtx_core.h#L131) drops the 250,000-unit floor. For T workers the estimated work per worker must reach the shared chunk size (8,192 by default). Replicating the accumulator must cost at most one worker's share in elements and at most 256 MiB. A single worker always qualifies. The old quarter-work test happened to give this relative limit at T = 4. It was more restrictive at two workers and less restrictive at eight. An intermediate version discarded the relative limit entirely.
* For a vector grouped sum with n rows and G groups, merging costs (T−1)G additions. Four workers need 12G ≤ n, two need 2G ≤ n. At 450,000 rows and 225,000 groups this allows two workers. [Isolated timings](scheduling.csv) were 1 ms with that rule, 2.25 ms using row count and memory alone, and 1 ms with the previous 250,000 floor. With ten groups all three took 0.25 ms. The estimates ignore cache misses, memory bandwidth and parallel merge speed. Some kernels include scratch in the accumulator estimate.
* [Matrix sums](../../c/src/groups.c) divide contiguous columns between workers. A vector still splits by rows. This deletes the model comparing passes and avoids replicated matrices. In an isolated four-worker test with about 4.2 million values and 20 groups, row-major width 64 fell from 4.65 to 0.98 ms, width two rose from 1.79 to 3.39 ms, and column-major width 64 rose from 0.97 to 1.33 ms. These are minima of six calls with the previous scheduler. Two columns now use at most two workers. [Structured sums](../../c/src/gsum.c) use the output directly for worker zero and merge each grouping in order.
* [Rectangular products](../../c/src/structured.c#L1840) drop max(4,096, 16n). With index maps a pair of terms can visit at most n distinct level combinations. Prefer row evaluation if any pair grid exceeds n. This ignores skew and repeated observations. When any explicit contrast matrix is present only the overall storage cap applies, since expanding dense contrasts by row doubled runtime in a Helmert case. The cap still applies to maps. The new fallback added about 0.25–0.88 ms in small boundary cases.
* Direct and partitioned dense products share one BLAS routine. Responses transpose once per block, eliminating 64-row strips. Removing the transpose entirely took 14.3 instead of 7 ms at 100,000 rows and 32 responses. [Predictions](../../c/src/tiles.c) retain level tables after two 500,000-row cases rose from 2 to 6 and 3.67 to 9 ms without them.
* [Contraction](../../c/src/contract.c) uses a unit contrast for the intercept and numeric terms. The last multiplication drops underflow zeros directly. [Gram actions and diagonals](../../c/src/rows.c) share the Jacobian reduction loop and interrupt handling. Worker choices and summation boundaries can change floating-point rounding.

[Grouped vectors](scheduling.R) · [Row kernels](rows.R) · [Large products](large.R) · [Timings in milliseconds](scheduling.csv). The first three timing columns isolate scheduler alternatives on the previous pass. The last four use the previous and complete builds in alternating order with BLAS restricted to one thread. Grouped vectors use four requested workers and check against serial sums. The other scripts check saved reference results.

The complete builds show a cost that the isolated comparison missed. At 450,000 rows and 225,000 groups, the previous build took 0.5–0.75 ms and the new build took 1–1.5 ms. This case sits exactly at the two-worker limit, where merging can consume the entire saving from splitting work even before initialization. At one million rows and 500,000 groups the ranges overlap (3–3.33 vs 3–4 ms). The 80,000-row single-worker cross-product went from 5–5.67 to 7.33 ms, which worker selection alone cannot explain. The 100,000-row full product with one worker took 19.67–20.33 vs 19.67–22.67 ms. These runs support simplifying the code with some accepted regressions. They do not establish a portable speedup.

### Earlier in-memory pass

This pass removed another 65 lines net from the canonical core. It leaves the preceding SQL implementation unchanged.

* [Row reductions](../../c/src/rows.c) reuse the scan work recorded when building the design. This removes the first-64-row sample, its allocation and column-fraction extrapolation. Actual support and the number of products per row can still differ from the estimate. Direct numeric blocks charge their selected width. The host can still sample for deduplication.
* [Sparse column construction](../../c/src/rows.c#L1400) now bounds extra counters by the number of input rows, (T−1)p ≤ n. [Worker sums](../../c/include/xtx_core.h#L168) use the common scheduling scale per worker instead of an independent 65,536-element switch.
* [Numeric panels](../../c/src/rows.c#L1773) share the normal block and workspace limits. The separate 64-row cap and 32-column eligibility gate are gone. A new regression test checks ordered fallback for unsafe products in a later panel. [Column fill](../../c/src/structured.c#L2710) reads contrasts or maps directly, saving 16 KiB of stack per worker.
* [Planning](../../c/src/plan.c#L347) no longer disables row programs whenever any value has been computed since the request began. A preview can decline to fuse a requested value while execution uses it after materialization. The test checks both the preview and the final products against dense calculations.
* [Paired factors](../../c/src/cells.c#L328) reuse the Cartesian lookup when smaller than the input, avoiding a full row map and a second table construction. Removing the feasibility check took 40 ms instead of 2 ms to select the same row plan on six 1,000-level factors and 100,000 rows. Keep the check.
* I kept the work floor provisionally. In a single-threaded BLAS build with four workers requested, disabling it for a 450,000-row grouped sum with 225,000 groups took 1.5 instead of 0.75 ms. With ten groups both versions took 0.25 ms. Neither comparison establishes 250,000 as a portable optimum.
* I rechecked the earlier interaction slowdown. Using repeated matrix-vector products helped the three-column case, but slowed a 100,000-row case with 128 numeric columns and a factor interaction from 48.7 to 77 ms. I kept the common symmetric BLAS path.

[Row benchmark](rows.R) · [Results](rows.csv). The two builds for that pass ran in that order and then in reverse, with one BLAS thread and one or four workers requested. All ten results agreed at tolerance 1e−9. For 80,000 rows the four-response matrix product on one worker fell from 9.0–9.3 to 7.3–7.7 ms. The one-worker Gram went from 12.7 to 13.3 ms. The four-worker sparse case varied from 1 to 2 ms. Each run reports the median of five batches of three calls.

### Dispatch changes

| Area | What went away | Current rule and tradeoff |
|---|---|---|
| Dense products | 32-column dot loop and host DDOT wrappers | Pack into the ordinary BLAS path. Small numeric products can cost more. Weighted and rectangular products still use their appropriate kernels. |
| Factor columns | Four-term minimum, 64-level maximum, temporary contrast lookup table | Pack eligible single-column terms directly in unsplit designs. Preserve factor multiplication order. |
| Runs | Whole-input sampling stride, minimum stride and 48-match cutoff | Probe adjacent pairs at each end of a block. Verify each run while accumulating. Dropping runs entirely slowed sorted data considerably. |
| Selected products | 4,096 minimum, timing ratio derived from 20 and 6 ns, two-stage cost request in both hosts | Use the selected route when the full temporary would be at least 16 times as large or full structured processing is unavailable. Direct unweighted numeric selections walk the upper triangle contiguously. Other selections still handle exceptional values, repeated and unordered columns. |
| Grouped products | Separate 2,000-row cutoff | Use one common block per group on average (2,048 rows). This remains a heuristic. Width and skew matter. |
| Parallel sums | Independent row floor and quarter-work combine test in the common scheduler | Bound workers by available units, work per worker, relative merge volume and 256 MiB extra accumulator storage. The budget excludes some auxiliary allocations. Sparse reductions may spend more time merging. |
| Group keys and crosstabs | Million-slot minimum allowance, insertion sort below 64 keys or at most 32 cells, paired sorting buffer | Direct maps use at most four integer slots per row. Use radix sort for keys, with a direct text-pair comparison, and in-place heapsort for unsorted buckets. |
| Linear algebra | Cholesky width floor, redundant finite scanners, separate 256 KiB panel budget | Require feasible dimensions and keep numerical checks with pivot fallback. Use the shared BLAS panel budget. The sparse quadratic width rule remains in C only. |
| Planner | Eightfold copy allowance, minimum response allowance of eight and wide-first exception | Write ordinary paired products directly. Only attach an explicit response square to an augmented Gram if p² ≤ n and r ≤ p. See [fusion](work/fusion/README.md). |
| Remote centering | Window and grouped covariance generators with engine, occupancy, width and cardinality cutoffs | Use the existing join with group means. Earlier [database measurements](../optimization-study/README.md) show some operations can slow down. External server performance remains unverified. |
| SQL predictions | Density heuristic based on DuckDB timing coefficients | Emit tests for dummies and eligible paired contrasts. Fall back to lists or joins for other cases. Generating dense tables for 512-level sum contrasts grew the SQL from 225 KB to 5.65 MB and CPU time from 0.48 to 5.87 s in a local DuckDB experiment. |
| Compiler hints | GCC unrolling and forced noinline in structured and grouped sums | Let the compiler decide. Performance can vary by compiler version. |

### What still deserves scrutiny

The [five-threshold study](thresholds/README.md) reports paired route timings, isolated worker policies, a serial control and numerical experiments. The exact cutoffs remain provisional. No production policies changed in the study.

* The 16-fold selection rule limits waste, but a direct row product still scales quadratically with selected width. Removing that guard made 64 of 128 numeric columns take 128 ms versus 29 ms for a full product on 65,536 rows in an isolated comparison.
* Keep the separate sparse quadratic width gate for now. At 400,000 rows, removing it increased a 20-column factor and slope workload from 4.3 to 11.7 ms. This supports protecting narrow designs without establishing 128 as optimal.
* The shared 8,192 scheduling scale, one-worker merge allowance, and default thread fraction still depend on workload and hardware. Resource ceilings bound individual allocations or families of buffers. They do not guarantee a process-wide memory ceiling.
* Rectangular products with mixed contrasts can allocate up to the total cap even when only one term has a dense contrast. SQL still uses grouping-set sparsity and scan budgets. Two-level summation still uses the 128 multiplier. Removing these decisions needs separate occupancy, backend and error measurements.

## Previous deletion pass timings

[Workload](large.R) · [Per-run results in milliseconds](large.csv) · [Forced Gram comparisons](gram.R)

The before build includes the initial cleanup. The after build includes the deletion pass. Run large.R with a common reference file as its argument, one BLAS thread and four available OpenMP workers. The first run saves results. Subsequent runs check every result at tolerance 1e−10. Each timing is the median of five batches of three calls on a constructed design. The order was before, after, after, before. Timings include the host call and dispatch. They exclude design construction. Sub-millisecond measurements are coarse.

Ranges below span both runs. Subset cases used 128 numeric columns including the intercept. Interaction cases used one 100-level factor, a slope and another numeric variable. Binary cases used 16 numeric columns including the intercept.

| Workload | Workers requested | Before (ms) | After (ms) |
|---|---:|---:|---:|
| 100,000 rows, full product | 1 | 20.0–20.7 | 19.7–21.7 |
| Same, select 2 | 1 | 19.7–20.0 | 0.7 |
| Same, select 16 | 1 | 19.7–20.0 | 5.7 |
| Same, select 32 | 1 | 20.3–20.7 | 20.3–20.7 |
| Same, select 32 | 4 | 15.7–16.3 | 8.3 |
| 400,000 rows, shuffled interaction | 1 | 1.0 | 2.3–2.7 |
| 400,000 rows, sorted interaction | 1 | 1.7 | 3.0 |
| 262,144 rows, no binary factors | 1 | 4.7–5.0 | 5.0–5.3 |
| Same, one binary factor | 1 | 10.0–10.3 | 6.7–7.0 |
| Same, three binary factors | 1 | 21.0 | 10.0–10.3 |

The direct numeric loop matters at the selection boundary. In an intermediate build the 32-column selection cost about 38 ms with one worker. Walking each output column contiguously restored the previous time without another size cutoff. This adds a branch on layout and weight presence.

The interaction slowdowns amount to about 1–2 ms per call locally. Repeated use can magnify that cost. An independent million-row crosstab test also showed a tradeoff. Shuffled 16-key buckets took 13.0 instead of 8.3 ms, while 4,096-key buckets took 30.0 instead of 74.9 ms. The single sorting algorithm eliminates per-worker sort buffers. These results are machine-specific.

## Verification

* The standard R suite reported 27,088 results across 153 files with zero failures. Python reported 3,126 passes, 462 skips and 16 warnings. The R thread file passed 617 checks, including new grouped and production tile cases. The standalone grouping checks passed 36 cases under ASan and UBSan. R and Python agreed on 1,900 in-memory comparisons (seeds 0–49). External SQL servers were not run.
* 500,000 random planner graphs passed sanitizer checks. Expression sanitizer checks covered lengths 1 through 139, scalar broadcasts, integer offsets and missing values. All 33 R golden plans passed with the revised response fixture. The cell refactor matched 160 serialized plans. Pivot fallback matched in 25,000 sanitizer comparisons. In 90 isolated QR comparisons, ranks and pivots agreed exactly and coefficients agreed to tolerance 1e−8.
* All 28 large workload comparisons passed against the previous build. The direct SQL tests now exercise both two-level contrasts and dense joins. Both packaged C copies match the canonical source.

## Baseline reports

| Read | Entries | Main questions |
|---|---:|---|
| [Shared execution policy](shared.md) | 16 | When do more workers pay? What do budgets actually bound? |
| [Row kernels and grouped sums](rows.md) | 37 | When can we skip a full Gram, a design term, or a dense panel? |
| [Structured products and assembly](structured.md) | 53 | Which dense, sparse, packed and direct paths can collapse? |
| [Grouping, keys, Gram operators and fusion](groups.md) | 54 | When do we sort, hash, replicate, precompute or combine scans? |
| [Contraction, QR, tiles and Accelerate](linear.md) | 46 | Which choices depend on BLAS, rank sensitivity or repeated solves? |
| [Local block planner](plan.md) | 21 | Which products run together, get reused or trigger replanning? |
| [SQL planning, prediction and translation](sql.md) | 48 | Which choices depend on a particular engine, index or workload? |
| [R host](r.md) | 33 | Where do model matrix shortcuts, caching and coercion change behavior? |
| [Python extension and experimental C](python.md) | 32 | Where do layouts, copies, optional work and GIL boundaries affect the decision? |
