# Before implementation at 52fa9a86

Historical comparison with 248adf33. All locations and outstanding findings below refer to the baseline. See the [implementation results](README.md) for current status.

## Review priorities

Updated for `main` at **52fa9a86** against the original audit at `248adf33`. Several old simplifications have landed. The highest priority now is to test **interacting thresholds**. For example, four one-column factors can raise the dense width from 29 to 33, which changes both factor handling and the BLAS routine in one step.

## What changed

| Earlier finding | Status at 52fa9a86 |
|---|---|
| Duplicate singleton copy in grouped contraction | **Removed.** [One loop](../../c/src/contract.c#L497) handles first-unit copies, and the separately serialized contraction plan is gone. |
| Direct grouped sums for 3–8 accumulator rows | **Removed.** The four-column loop in [gsum.c](../../c/src/gsum.c) is a separate optimization. |
| Separate R fill scheduling, map cache up to 128 levels, host row cache | **Retired.** Dense fill is shared. The [map decision](../../c/src/structured.c#L2838) still compares levels with block rows, and GCC unrolling moved to shared code. |
| Numeric Gram dot products for p ≤ 8 | **Replaced.** The [current test](../../c/src/structured.c#L1507) allows up to 32 dense columns even within a mixed design when unweighted, unpacked and unsplit. Source cites two OpenBLAS builds. |
| Group coding had different range policies by host | **Consolidated.** The million-entry floor survives and now applies to both hosts through [keys.c](../../c/src/keys.c#L217). |
| Unreachable L=1 cases, oversized crosstab scratch, GCC noinline, cache assumptions | **Still present.** See the deletion candidates below and [linear algebra](linear.md). |
| Selected and grouped Gram cutoffs, reduction thresholds and SQL windows | **Still present.** Recheck timings because both competing kernels and setup costs have changed. |

## What I would simplify first

1. Remove the L=1 bodies at [structured.c 2174](../../c/src/structured.c#L2174) and [2321](../../c/src/structured.c#L2321) after asserting the invariant. Both paths require off[t] = −1, which [dense_part](../../c/src/structured.c#L413) assigns only for unskipped terms with L different from one.
2. Bound [crosstab sorting scratch](../../c/src/groups.c#L462) by the smaller of largest bucket and maximum possible distinct second keys. Defer extra summation storage until weights require it. Check skew and 32/33 distinct keys.
3. Avoid [selector buffers for full Gram products](../../c/src/rows.c#L2164) when neither side selects columns. Verify wide designs, repeated selections and mixed full/selected calls.

## New experiments in priority order

| Decision | Why it matters | Smallest useful comparison |
|---|---|---|
| [Factor promotion](../../c/src/structured.c#L1740) and [dot products](../../c/src/structured.c#L1484) | At least four eligible single-column factor terms with ≤64 levels can become dense. The dot threshold can then switch the entire dense product to SYRK. | Cross promotion on/off with dots on/off on the same inputs. Try 28–33 numeric columns, 3–5 eligible terms and 63–65 levels. Include packing, multiple BLAS builds and numerical comparisons. |
| [Block planner](plan.md) | Structured Gram pairing requires p² ≤ 8n. Response width normally cannot exceed max(p,8). Candidate order, fresh values and whether Y'Y is requested also matter. | Compare forced separate calls and augmented Grams at n=2,048 and p=127–129. Reorder responses, include rejected plans and record peak memory. |
| [Run detection](../../c/src/structured.c#L244) | Step floor(n/64) must be ≥4, then >48 adjacent matches select the run loop. The number sampled varies. Periodic codes can match the stride. | Test n=255, 256, 319 and 320. Keep the same counts and rotate periodic, sorted and shuffled codes. Compare always using the ordinary loop. |
| [Rectangular cross-product](../../c/src/structured.c#L1959) | Estimated cells must satisfy the table cap and ≤max(4096,16n). The Cartesian bound can overstate occupied cells. | Compare forced rows on both sides of the relative cutoff while retaining the memory cap. Vary shared factors and occupancy. |
| [Threads and two-level sums](shared.md) | Half-capacity default, cached quota and a 128× work ratio affect speed, accuracy and scratch. Additional totals can be allocated even at one worker. | Hold T fixed while varying flush intervals. Compare accuracy on long repeated weights and cancellation, peak bytes and elapsed time. Test quota policy separately. |

## Correctness findings to check separately

These are static risks without reproduced runtime failures. The previous R failure is closed.

* **Still present.** [chol.c 820–822](../../c/src/chol.c#L820) reads loss before checking negative rank. Early returns at 708 and potentially 737 can leave it unwritten. Move the comparison after the rank check.
* **Still present.** [structured.c 1592](../../c/src/structured.c#L1592) and [2144](../../c/src/structured.c#L2144) can form a pointer one before the allocation for one-based factors. Apply the shift inside the index.
* **Newly flagged.** [cells.c 835](../../c/src/cells.c#L835) forms a partition pointer beyond an exact-size buffer when q is positive and no factor workspace was reserved. Form it only when needed and validate lengths first.
* **Newly flagged.** [dialect.c 600](../../c/src/dialect.c#L600) advances five bytes before checking token type and prefix. A short final token can put the pointer beyond the string. Check the prefix at the original position first.

## Inventory and verification

Six parallel reviews plus inspection of the shared header, linear algebra and production planner. **275 core entries and 65 host entries across nine reports**. The two Accelerate entries previously in prose are now tabulated. Entries group related decisions, sometimes covering the same predicate at both host and core levels. The difference includes changed report granularity. It is not a count of new branches. The scope is optimization decisions in tracked C code, excluding routine validation and operation selection unless they affect a shortcut or fallback.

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

Verified that the canonical sources and headers match both packaged copies byte-for-byte. Ran the [planner harness](../../tools/fuzz-plan.c) on 50,000 graphs under ASan and UBSan. It completed successfully, with at most four plans per graph. It tests scheduling without numerical data. No new performance benchmarks or full package test suites were run.

## Earlier crossover experiments still worth running

| Decision | Why the boundary is suspect | Smallest useful comparison |
|---|---|---|
| [Selected Gram](../../c/src/rows.c#L2067) | 4,096 full entries, 16-fold shrinkage and a 4× estimated-work ratio. The last comes from 20 vs 6 ns, excluding moment preparation. | Compare selected-only with full plus gather where memory permits. Sweep p=63–65, selection fractions and row support. Include cost of the host estimate. |
| [Grouped Gram](../../c/src/rows.c#L2085) | 2,000 rows/group comes from 50 columns and 200k rows. Average size hides skew. | Compare one grouped row pass with stable partition plus structured calls. Hold n/G fixed while varying width, empty groups, order and skew. Include the Python snapshot. |
| [Reduction scheduling](shared.md) | Two simultaneous floors, 8,192 rows and 250k estimated operations per worker, plus a 25% combine proxy and 256 MiB scratch ceiling. Grouped column splitting can bypass the work floor. | Remove one floor at a time, holding the byte ceiling, polling and tile sizes fixed. Compare column-only vs row scheduling for both memory orders. |
| [Direct group coding](../../c/src/keys.c#L217) | Both hosts now use max(4n, 1M) capped at INT_MAX/2 for eligible numeric ranges. Even two distant keys can trigger a full map scan. | Compare against hashing including sort/recode and allocations. Sweep span at fixed n and n at fixed span. Evaluate a relative memory bound against the current floor. |
| [Cache and BLAS](linear.md) | Group contraction assumes 256 KiB L2. Panels assume 512 KiB. Sparse quadratic recommendation and speculative Cholesky both use p≥128 for unrelated reasons. | Compare unblocked and current blocking. Independently drop each width floor, keeping support, feasibility, conditioning and rejection checks. Include failed speculative work. |
| [SQL within-group moments](../../c/src/sqltext.c#L807) | Windows depend on 50k groups, width ≤2 and dialect-specific occupancy. Group covariance has a separate 2k-group and width-three boundary. | Force ordinary joins vs eligible alternatives with and without indexes. Vary width and skew independently. Inspect plans, spills and transfer. |
| [SQL prediction](../../c/src/sql.c#L1360) | The sparse test rule extrapolates DuckDB 1.x per-level timings across data sizes and engines. | Preserve one-hot handling. Compare tests only for one-hot vs the current density rule, including SQL size and parse time. |

## Evidence and decision rule

* [Earlier grouped-sum experiments](../tried-and-dropped.md) report a 2–6.5× end-to-end slowdown in one family when structured execution was disabled, plus extreme values and wide factors that need the row route. That supports keeping both capabilities. It does not identify the best crossover.
* [Earlier SQL experiments](../optimization-study/README.md) report a PostgreSQL win from a window on 100k rows and 50k groups. [Backend comparisons](../optimization-study/backends/README.md) and [integrated results](../optimization-study/ols/implementation.md) provide starting workloads. A winning point cannot establish the exact switch boundary.
* For each candidate compare current dispatch with each legal forced route and the simplest proposed replacement. Record which path actually ran, failed attempts, setup, elapsed time, peak memory and result differences. Randomize paired runs after warmup. Include cold and reused designs. Repeat on different BLAS libraries, CPU families and thread counts before treating a timing ratio as portable.
* Prioritize exact agreement for indices, masks, labels, diagnostics and fixed-order results. Check tolerances, rank, pivots and residuals when arithmetic changes. Include exceptional scales, missing codes, cancellation, duplicate selections and interrupts. A faster plan that silently changes these fails the comparison.
* Prefer deleting a branch when the simpler route stays within measurement noise or the workload's accepted regression budget and preserves resource bounds. Where both routes win in distinct regimes, prefer observable quantities such as output bytes, support and reuse. Keep a fitted constant only with a reproducible workload showing what breaks without it. Avoid adding an autotuner before establishing that both paths deserve maintenance.
