# What the consolidation removed

At `38938e6f`, XtX has **1,184 fewer maintained production lines than
main**. The metadata work added **2,170** since `3d540ce7`, giving back
about two thirds of the earlier reduction. Retiring block capture
simplified execution. Handling ownership, groups and direct blocks in
both bindings accounts for much of the subsequent growth.

## Source count

| Maintained code | Main `4f94fb5e` | Start `3d540ce7` | `38938e6f` | Δ vs main | Δ vs start |
| --- | ---: | ---: | ---: | ---: | ---: |
| C core | 19,624 | 18,783 | 19,167 | −457 | +384 |
| R and native binding | 24,520 | 22,673 | 23,672 | −848 | +999 |
| Python and native binding | 16,140 | 15,474 | 16,261 | +121 | +787 |
| **Total** | **60,284** | **56,930** | **59,100** | **−1,184** | **+2,170** |

Direct tree comparisons with `git diff --no-renames --numstat` give
12,505 additions and 13,689 deletions against main, or 3,634 additions
and 1,464 deletions against the start. The [inventory](inventory.py)
counts physical lines including comments in `.c`, `.h`, `.R` and `.py`
files immediately under `c/src`, `c/include`, `r/R`, `r/src`,
`r/inst/include` and `python/src/XtX`. Nested synchronized copies, tests,
benchmarks and separate documentation files are outside the count.

Nine deleted files account for 5,069 lines on main. These were the C
fusion scheduler (1,459), R's two fuse and three graph files (2,276)
and Python's recording, graph and compressed graph files (1,334).
Their replacements also cost code. [reduce.c](../../../c/src/reduce.c)
now contains 1,717 lines. Since the start, the R and Python block
constructor files alone grew by 358 and 245 lines respectively.

## Where execution is shared

- **Compilation and binding.** Ordinary calls execute immediately.
  Restricted functions compile once. [plan.c](../../../c/src/plan.c)
  also defines ordinary primitives. Matching ordered operands and row
  instructions can share a reduction. Different outputs can still
  share projections and factor decoding.
- **Ownership.** Local bindings resolve the inputs used across both
  stages before copying borrowed buffers. Unused designs can supply
  shape alone. Private storage can be reused. R ties its dense snapshot
  to the validated buffer. Python also caches owned dense handles.
  `design_own()` snapshots all supplied inputs up front for reuse.
  Cached moment offsets require a fresh structural match at execution.
- **Ordered scales.** [rows.c](../../../c/src/rows.c) rounds each scale
  in order and applies an outer scale after combining entries.
  Scaling `2^600` twice by `2^-600` leaves `2^-600`. Folding the scales
  first gives zero. An explicit product weight applies to completed
  entries. Otherwise, when whole-row scale counts differ, the last
  multiplier on the longer side supplies the weight. Buffer identity
  can enable symmetry but never decides where rounding happens.
- **Factor moments.** An indicator and slope with the same one-hot
  encoding overlap only at matching levels. With the intercept traded
  for the reference level, 64 indicators face 63 slopes. The pair needs
  at most 63 cells per group across 4,032 positions. A factor fixed by
  the grouping needs just one bucket on that axis. Equal dimensions
  alone never establish shared membership.
- **Signed contrasts.** Eligible tables of zeros and ±1 use full level
  buckets. The reducer merges the signed sums and corrections before
  rounding each answer. Prediction visits the nonzero coefficients
  in column order. Building sparse indices in both directions costs
  time and memory. A work estimate limits expensive combinations of
  supports. General contrasts and exact retries still need row entries.
- **Selected products.** Local scores, indicator transpose products,
  Grams and Gram diagonals can narrow the operand before accumulation.
  `select_view` preserves order and repeats. It can skip unused terms or
  point directly to numeric columns. A selected diagonal writes only
  `k` values, but the position map still needs `p + 1` offsets and `k`
  positions. Some structured readers need parent-width scratch too.
- **QR shifts.** Local and remote structured designs share basis checks
  in [chol.c](../../../c/src/chol.c). A sample can suggest a shift.
  The terms and contrasts must support it, including separate indicators
  in `0 + f + f:x`. The core declines shifts whose required nonzero
  coefficients lose range. Rank decisions, refinement and local
  fallback remain part of the solve.

## Remaining deletions worth pursuing

1. **Narrow predictions before multiplying.**
   [R](../../../r/R/subcols.R) and [Python](../../../python/src/XtX/_algebra.py)
   still pad coefficients to parent width, collapse repeats and repair
   exceptional rows in dense blocks. Use the selected reader once it
   handles repeated contributions and omitted nonfinite columns.
   Grouped descriptive statistics can also allocate `G × p` before
   returning `G × k`. Preserve their summation order and missing-value
   rules when narrowing them.
2. **Choose the ordinary product form once.** R's `xtx_gram_parts` and
   Python's `_full_product` still classify simple weights and same-design
   products before C's `product_weight` and `same_parent` handle general
   inputs. Give C the operands and their identity once. Preserve direct
   dense access and host argument checks. Compare one-shot calls
   including setup before removing the short paths.
3. **Review independent scalar loops.** The matrix-free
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
