# What the consolidation removed

At `b70041bd`, XtX has **1,605 fewer maintained production lines than
main** and **1,749 more** than at the start of the metadata work. The
largest deletions came from retiring block capture and separate local
grouped sums. Both bindings gained code for ownership, groups and
direct blocks.

## Source count

Main is the 31 December 2026 snapshot. The metadata baseline and
reviewed revision both date to 1 January 2027.

| Maintained code | Main `4f94fb5e` | Start `3d540ce7` | `b70041bd` | Δ vs main | Δ vs start |
| --- | ---: | ---: | ---: | ---: | ---: |
| C core | 19,624 | 18,783 | 19,018 | −606 | +235 |
| R and native binding | 24,520 | 22,673 | 23,486 | −1,034 | +813 |
| Python and native binding | 16,140 | 15,474 | 16,175 | +35 | +701 |
| **Total** | **60,284** | **56,930** | **58,679** | **−1,605** | **+1,749** |

Direct tree comparisons with `git diff --no-renames --numstat` give
13,018 additions and 14,623 deletions against main, or 4,392 additions
and 2,643 deletions against the start. The [inventory](inventory.py)
counts physical lines including comments in `.c`, `.h`, `.R` and `.py`
files immediately under `c/src`, `c/include`, `r/R`, `r/src`,
`r/inst/include` and `python/src/XtX`. Nested synchronized copies, tests,
benchmarks and separate documentation files are outside the count.

Nine deleted capture and planning files account for 5,069 lines on main.
The C fusion scheduler contributed 1,459, R's two fuse and three graph
files 2,276 and Python's recording, graph and compressed graph files
1,334. Their replacements also cost code.
[reduce.c](../../../c/src/reduce.c) now contains 1,856 lines.
Since the start, the R and Python block constructor files grew by
358 and 245 lines respectively. The two
selected-projection commits (`04239e12` and `6921e18c`) removed a net
92 lines across the core and bindings.

From `6921e18c` to `2c1d2930` the count fell by 460 to 58,622.
Removing `c/src/gsum.c`, the plain matrix sum in `groups.c` and their
host routes saved 622 lines net (`1d3b7a22`). Scheduling dense scores
by column or row added 93 (`7ac8273d`).

From `2c1d2930` to `b70041bd` the count grew by 57 lines. Embedded
help accounts for 46 (`2201b9bf`, `70487661`). Checking column totals
and recovering finite means added 19 (`15623752`). Converting one R
column at a time and sharing the missing-value code added six (`a449e01e`).
Reading sparse row selections directly saved 19 (`d7f4152f`). Sharing
a group check within a call added five (`58be58bb`). All changes are
net counts.

## Where execution is shared

- **Compilation and binding.** Ordinary calls execute immediately.
  Restricted functions compile once. [plan.c](../../../c/src/plan.c)
  also defines ordinary primitives. Matching ordered operands and row
  instructions can share a reduction. Different outputs can still
  share projections and factor decoding.
- **Grouped sums and scores.** [R](../../../r/R/primitives.R)
  (`xtx_p_checked_sums`) and [Python](../../../python/src/XtX/_rows.py)
  (`totals`) request a transpose product with a unit or supplied response.
  A prepared `Xᵀu` uses the same result record. Selected or scaled inputs
  can enter through [`xtx_rows_crossprod`](../../../c/src/rows.c).
  These paths meet at `xtx_reduce_rows`. For eligible dense inputs,
  `grouped_score` weighs the cost of splitting rows and merging totals
  against assigning whole columns to workers.
  Both use the same checked accumulator. Computed responses and uncertain
  column results go through the row program. A completed range check
  of the [shared group codes](../metadata/PROBES.md#checking-shared-group-codes)
  covers later outputs and retries within that call only.
- **Sparse weights in R.** For `crossprod(W, X)`,
  [R](../../../r/R/algebra.R) uses the columns of sparse `W` as groups.
  The reducer reads the row of `X` selected by each stored entry. One
  checked dot per result replaces the sum of rounded layers and the
  separate dense route for frequently selected rows. A stored zero
  multiplies its row. An absent entry skips it. Host-only designs
  need one source column at a time.
- **Grouped accuracy.** Local sums, means and indicator products keep
  membership, labels and group order. A group with `2^60, 1, -2^60` sums
  to 1. A separately supplied weight stays in the dot product. Explicit
  scaling rounds each entry first. If a total overflows, unweighted
  means retry with a common power of two applied to the contributions
  and count. Only cells with an infinite total and finite retry change.
  See the [arithmetic contract](../ARITHMETIC.md#grouped-sums-and-means).
- **Ownership.** Local bindings check dimensions and row alignment for
  all designs. They snapshot the inputs needed by any result across both
  stages, even if a call requests fewer outputs. Private columns can be
  shared. Borrowed buffers are copied. Dense snapshots can be reused
  for the same owned storage. `design_own()` pays for all supplied inputs
  up front. Binding a column subset requires a dense matrix.
- **Ordered scales.** [rows.c](../../../c/src/rows.c) rounds each scale
  in order and applies an outer scale after combining entries.
  Scaling `2^600` twice by `2^-600` leaves `2^-600`. Folding the scales
  first gives zero. An explicit product weight applies to completed
  entries. Otherwise, when whole-row scale counts differ, the last
  multiplier on the longer side supplies the weight. Buffer identity
  can enable symmetry but never decides where rounding happens.
- **Factor moments.** For one shared membership, full indicators, treatment
  coding that drops the first level and signed tables can use one
  bucket per level. A reordered map shares only with an identical map.
  Cached offsets require a fresh match of these relationships at each
  execution. When two treatment terms share 64 levels and the intercept
  replaces the omitted indicator, their 64 × 63 block needs just 63
  cells per group. Pairing full indicators with 63 treatment slopes
  retains all 64 buckets for reuse. Grouping by the factor itself
  fixes the level and reduces that axis to one bucket.
- **Signed contrasts.** Eligible tables of zeros and ±1 use full level
  buckets. The reducer merges the signed sums and corrections before
  rounding each answer. Prediction visits the nonzero coefficients
  in column order. Building sparse indices in both directions costs
  time and memory. A work estimate limits expensive combinations of
  supports. General contrasts and exact retries still need row entries.
- **Selected columns.** Local predictions, scores, indicator transpose
  products, Grams and Gram diagonals can use `select_view` to skip unused
  terms or point directly to numeric columns. Grouped sums can write
  the `G × k` result for `k` selected columns directly. A Gram diagonal squares
  entries and bypasses the mapped linear score. It writes `k` values.
  The map still uses `p + 1` offsets and `k` positions. Some structured
  readers need parent-width scratch.
- **Predictions.** Both bindings dropped local coefficient padding and
  caches of rows containing omitted nonfinite entries. Repeated columns
  keep separate coefficients. For example, summing `2^60, 1, -2^60`
  first could erase a copy of the column. General row projections and
  the prepared sparse loop share [`xtx_project_entries`](../../../c/include/xtx_arithmetic.h)
  for compensation and exact replay. One loop handles one or many
  coefficient vectors.
- **QR shifts.** Local and remote structured designs share basis checks
  in [chol.c](../../../c/src/chol.c). A sample can suggest a shift.
  The terms and contrasts must support it, including separate indicators
  in `0 + f + f:x`. The core declines shifts whose required nonzero
  coefficients lose range. Both local bindings decline centering
  across successive row scales because intermediate rounding can
  invalidate the transform. QR can then correct the factor from the
  actual rows. Rank decisions and refinement remain separate.

## Paths with distinct contracts

- **Other grouped operations.** SQL uses the database's arithmetic.
  [Database assembly](../../../c/src/assemble.c) still calls
  `xtx_core_gsum_contract` to apply encodings to returned totals.
  Sparse crosstabs and the centered variance calculation also retain
  distinct implementations.
- **Host fallback.** [R](../../../r/R/subcols.R) still uses dense blocks
  for unsupported selected projections and nondefault `matprod`.
  It revisits rows with missing results to preserve base R's distinction
  between `NA` and `NaN`. The remote R path still pads coefficients.
  [Python](../../../python/src/XtX/_algebra.py) still uses dense blocks
  for selected finiteness checks. Both bindings can collapse `V` in
  `quadratic_diagonal(X, V)` when all selected positions refer to one
  column and range checks allow it.

## Remaining deletions worth pursuing

1. **Choose the ordinary product form once.** R's `xtx_gram_parts` and
   Python's `_full_product` still classify simple weights and same-design
   products before C's `product_weight` and `same_parent` handle general
   inputs. Give C the operands and their identity once. Preserve direct
   dense access and host argument checks. Compare one-shot calls
   including setup before removing the short paths.
2. **Review independent scalar loops.** The matrix-free
   `jac_gram_reduce_rows` still computes its own dot and scatter.
   For `diag(X V X')`, `xtx_quad_row` rounds an inner dot before the
   outer sum. Neither inherits the [Gram cell target](../ARITHMETIC.md).
   Share arithmetic only where it preserves the rounding contract
   without materializing a Gram or an `n × p` intermediate.

Keep the streaming [callback](../../../r/inst/include/xtx_tiles.h) and
[database assembly](../../../c/src/assemble.c) paths. Both still use
[structured.c](../../../c/src/structured.c). Prepared DuckDB queries and
ordinary SQL have different grouping and source contracts.

This is a source audit. Judge proposed removals with [independent
references](../metadata/REFERENCES.md), [setup and reuse
measurements](../metadata/PROFILING.md) and [complete fits](../metadata/FITS.md).
