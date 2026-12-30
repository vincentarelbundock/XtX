# SQL review follow-up

The [review](README.md) records the baseline at `cea8109a`. Claude reproduced the discrepancies on that revision and reviewed the working diff in the Herdr tab “Claude SQL review”. The changes below include the five corrections from that review.

## Database work

Counts are statements that read the data after layout discovery. One statement can do several scans. In particular, the sparse DuckDB plan reads the original source once and reads its materialized projection in each branch.

| Request | Before | After | Cost or benefit |
|---|---:|---:|---|
| Python weighted mean of a simple design | 2 | 1 | The sum of the weights shares the numerator's projection. Without an intercept it adds one aggregate. |
| Python grouped weighted mean in the shared corpus, including level discovery | 3 | 2 | The denominator sums the same factor cells. R already met the two-query bound. |
| DuckDB Gram with 9 or 11 factors and 10 numeric columns | 1 | 1 | At 100,000 rows, the original trial measured 676 to 200 and 1,089 to 241 CPU ms respectively. |
| Fused Gram and right-hand side or column sums on those designs | 2 | 2 | The per-branch sums stay sparse. |
| Fused plain and weighted Grams with 9 factors | 1 | 2 | CPU time fell from 1,843 to 485 ms on the same 100,000-row fixture. Reading an expensive source twice can reverse the gain. |
| Two identical Grams at that size in the callback API | 1 | 2 | The sparse SQL cannot be fused. Smaller sparse plans already had this behavior. Compute once and reuse the result when the two requests are identical. |
| Separate scalar and per-level sums in the 4,000-level example | 1 fused | 2 | Estimated transfer falls from 33,540,000 values to 524,386. Same-key requests can still share. |

The DuckDB cutoff is now 55 sets. Claude independently measured a gain for 36 sets, including weighted inputs, and small trials also favored 66 and 120 sets. The tests exercise 36, 55 and 66 sets. The decision to stop at 55 reflects the range tested across both small and large row counts. The timings are CPU measurements on a shared machine. Skew, expensive views, parallelism and memory pressure can change the trade-off.

## Correctness and robustness

- Both bindings avoid discovering factor levels just to estimate a fusion. R uses the same helper for previews. A planning or splitting error reaches every suspended caller. Claude also reproduced the R hang on the original revision.
- The planner checks the union of aggregates and required NULL indicators before merging groups. It retains the original same-key groups when the projected result exceeds the budget.
- DuckDB grouping preserves exact integers and decimals. Raw expression keys use a lazy zero-row type binding. Text collation applies to the complete expression. Retained exact IDs travel as text and convert back to Python integers or decimals. This costs conversion work and can increase bytes transferred for those columns.
- R validates every fallback response and offset, keeps the level policy of the corresponding in-memory fit or standalone design, and skips repeated validation when the levels and filtered source agree. Text comparisons respect case even on a case-insensitive DuckDB column.
- R and Python keep scales and weights separate for weighted sums. The product guards avoid premature overflow. Grouped means use the projected weights. Missing weights still affect only their group.
- Recognized volatile calls and sampling prevent fusion. A column summary shares one draw per input column across its aggregates. A scan that would replay a recognized volatile input raises an error. Unknown user-defined functions can still change values between evaluations.
- SQLite preserves rows for unary extrema, includes generated table columns and nests large compound queries. The 1,001-set case still has 1,001 branches inside one statement. Repeated simple responses share an input projection. Distinct calls keep separate projections.
- The expression builders avoid expansion for nested DuckDB logs and R multi-argument extrema. R logical operations coerce numeric NaN to missing. The finite `log1p` calculation avoids intermediate overflow. Python selectors use fewer temporary arrays and keep their predicted values after the caller changes the coefficients.

## Remaining limits

The general 30-key grouping mask limit, very wide projections of **distinct** inputs and SQLite division expansion remain. The nesting rule assumes SQLite's usual 500-term compound limit. Nested binary Python extrema can still grow quickly. No external database servers or RSQLite were exercised. The [probes](probes.py) and [R probes](probes.R) preserve the original examples. The automated tests check the fixes and include multi-request and empty-input cases.

## Verification

Before the five review corrections, the broader run passed 610 Python tests and 5,960 R checks across 33 R files. Python skipped 344 tests and emitted two matrix multiplication overflow warnings in extreme-value tests.

After the corrections, the focused rerun passed 214 Python tests with 61 skipped and all 2,184 R checks across 16 files. The R golden SQL remained byte-for-byte identical. Both `make sync-check` and `git diff --check` passed.
