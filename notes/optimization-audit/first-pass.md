# Initial implementation review

Historical snapshot before the deletion pass. [Current results](README.md) supersede these decisions. The CSV and HTML now show the latest dispositions. The promotion benchmark requires the earlier source with both macros. The current gram.R uses the revised block size and selection API.

## Implementation results

Every decision has a disposition and a reason in the [register](core.csv). Decision descriptions, risks, source links and detailed reports preserve the baseline at 52fa9a86. The last two fields record what happened during this pass. The [historical comparison](baseline.md) explains what had already changed since 248adf33.

| Disposition | Families | Meaning |
|---|---:|---|
| Changed | 67 | Simplified code, bounded storage, removed work or corrected a guard. A surrounding timing policy may still be in place. |
| Retained | 163 | Kept the decision for the reason recorded, often a numerical, compatibility or memory constraint. |
| Benchmark | 45 | Kept the policy pending stronger evidence. Some have local results below. |

### Changes by area

* **Grouping and keys.** Removed the million-entry minimum allowance for direct indexing. The table now needs at most four integer slots per input row, subject to the integer limit. Sparse factor codes also respect that bound. Wider ranges pay for hashing and ordering observed keys. The factor of four is still a policy choice. Crosstab workers now size sorting scratch by both bucket size and possible distinct keys.
* **Structured products and assembly.** Removed two unreachable single-level loops, shared cell accumulation and skipped unnecessary order checks and scratch. Reused self-pairs and consolidated validation. Moved one-based offsets into indexes to avoid forming pointers before arrays.
* **Rows and reductions.** Allocate selection scratch only for selected sides. Share panel budgeting and mean scans. Skip unused grouped-sum work. Combine contiguous output slices in the original summation order.
* **Planning and linear algebra.** Reuse pair predictions, prerequisite traversal results, transposes and numeric packing. Avoid constructing a zero predictor for dense quadratic-only work. Check rank before reading loss and release temporary storage on early exits.
* **SQL and memory safety.** Reuse set identifiers and formatting capacity. Check SQL token prefixes before advancing pointers. Validate cell workspace lengths before forming partition pointers.

The production changes touch 17 of 18 canonical files. The Accelerate header is unchanged. The diff adds 443 lines and removes 415. The main reductions are in duplicate work, branches and temporary storage. Extra checks and shared helpers contribute to the net increase.

## Measurements

These are local comparisons. They establish where removing a path could hurt and where a policy deserves another look. They do not establish portable crossover points.

### Selected and grouped products

Run [gram.R](gram.R) against the installed R package with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Each pair passed a numerical comparison at tolerance 1e-10. Values below are median milliseconds per call over seven alternating batches. Short timings have coarse resolution. The script compares the routes directly and queries the selection policy separately. It excludes the time to decide.

| Numeric columns | Rows | Selected width | Selected | Full then subset | Policy |
|---:|---:|---:|---:|---:|---|
| 63 | 4,096 | 2 | 0.1 | 0.6 | Full |
| 64 | 4,096 | 2 | 0.1 | 0.5 | Full |
| 128 | 4,096 | 2 | 0.2 | 1.8 | Full |
| 128 | 4,096 | 16 | 0.5 | 1.8 | Full |
| 128 | 256 | 2 | 0.1 | 0.4 | Selected |

**Highest priority for retesting.** The full product also reads rows. At width 128 and 4,096 rows, the direct two-column case compares 16,384 output entries with 4 × 4,096 × 2 = 32,768 and loses the policy test. That comparison gives no credit for avoiding work on the other 126 columns. Compare a simple always-selected rule for narrow numeric subsets across BLAS libraries, including setup, duplicate selections and peak bytes.

| Columns | Rows per group | Grouped rows | Partition and compute |
|---:|---:|---:|---:|
| 4 | 2,000 | 0.4 | 0.4 |
| 16 | 2,000 | 1.2 | 0.6 |
| 48 | 2,000 | 8.6 | 2.2 |
| 4 | 8,000 | 0.8 | 0.6 |
| 16 | 8,000 | 4.0 | 1.8 |
| 48 | 8,000 | 31.0 | 7.2 |

Four balanced, shuffled groups show that the benefit varies with width at the same group size. Keep both routes while checking smaller groups, skew and empty groups.

### Factor promotion and dense products

[All 90 measurements](promotion.csv) · [R workload](promotion.R)

Build six separate copies with DOT_COLS set to 0, 32 or 1000 and DUMMIES_MIN set to 4 or 1000 in the packaged structured.c. Run each separately with one OpenMP and BLAS thread. For this workload 0 disables dots, 1000 allows dots whenever eligible and 1000 as the promotion minimum disables promotion. Each case uses 16,384 rows and 0, 4 or 8 binary factors. Numeric width includes the intercept. Five batches of 10 or 25 calls use median elapsed time per call. All variants agreed with dense cross-products at tolerance 1e-11.

At the default dot cutoff, promotion reduced 16 numeric columns plus eight factors from 3.24 to 0.48 ms and 28 plus four from 2.90 to 0.80 ms. With promotion enabled, forcing eligible dots versus disabling dots gave 0.20 versus 0.24 ms at 16 numeric columns alone and 1.40 versus 1.10 ms at 33 plus eight. Keep promotion. These measurements leave the exact 4-term, 64-level and 32-column boundaries unresolved.

### Worker reductions

[All 21 measurements](combine.csv) compare the original combine loop, a serial loop over contiguous arrays and the new sliced loop. GCC 15.3 used -O3 -ffp-contract=off -fopenmp. Each size rotated the three implementations for six batches and discarded the first batch. The reported times are medians in microseconds per call. The changed loop beat the original in all tested cases. Four workers at 65,536 entries went from 26.87 to 11.93 µs and at 1,048,576 from 371.20 to 359.96 µs. The serial loop often won for short buffers. Keep the existing 65,536 launch threshold pending measurements of team overhead on other machines.

## Verification

* Canonical C and both packaged copies match. R reported 26,952 results across 151 files with zero failures. Python reported 3,104 passes, 462 skips and 17 warnings. The new tests cover grouping boundaries.
* R and Python agreed on 280 comparisons across seeds 0–4 in memory and DuckDB. External database servers were not exercised.
* The planner passed 100,000 randomized graphs under sanitizers. Comparing 500,000 graphs against the prior planner produced identical plans. Generated SQL and mappings matched the baseline in the four-dialect comparison. These checks cover planning and rendering, separate from database execution.
