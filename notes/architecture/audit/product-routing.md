# One numerical decision for weighted products

**Put local algorithm selection in C.** Keep source syntax, validation of host objects, ownership, labels and error presentation in R and Python. Start with full products of plain operands. Extending the same decision to selections and groups needs more information than the row executor accepts today.

Static trace of `1086f9fa`. References below use paths relative to `r/R`, `python/src/XtX` and `c/src`. The [runtime traces](NEXT.md#3-assign-local-product-selection-to-c-in-stages) cover two of these routes.

## What is shared already

- `plan.c:188–211` compiles the ordinary `weighted` and `mixed` primitives with the same compiler used for prepared functions. Both describe a right-hand scale and a crossproduct. Introducing another expression language or another weighted BLAS entry point would duplicate this work.
- R `row_program.R:13–42` and Python `_plan.py:110–139` send ordinary primitives and bound programs to `xtx_reduce_rows`. Prepared calls select the live results first (`prepared.R:155–165`, `_prepared.py:456–468`). A grouped outer product is a second reduction.
- `tiles.c:1935–1958` recognizes one continuous matrix term and resets the borrowed view's validation flag. For ungrouped, same-slot dense products, `1753–1773` borrows real row weights or stages computed weights within budget. `1647–1658` checks the tiled result and replays vulnerable entries. Range failure can use wider arithmetic. Mapped factors use compensated cell sums. Other layouts, grouped Grams and weighted rectangular dense products use general row entries (`1735–1742,1783–1796,1837–1923`). A completed symmetric result mirrors the triangle.

## Where the decision forks

| Request | Current route |
|---|---|
| Plain design with one right scale | R `algebra.R:1620–1639` tries a primitive for either spelling, including different designs. Python `_ops.py:42–82` recognizes a shared base and sends both spellings to the same Gram method. Its dense helper `_rows.py:57–67` calls the same primitive first. |
| Several numeric terms, or distinct structured designs | Python skips the primitive for composite numeric Grams and distinct structured operands, trying `_core.gram` or `_core.cross` (`_design.py:668–688`, `_algebra.py:713–728`). R can enter the row executor first. The older structured kernels reuse distinct moments by factor union (`structured.c:1729–1768`). Prepared programs do not try these host fallbacks. |
| Multiple scales, combinations, subsets, groups | Both hosts choose folds, selected versus full products, partitioning and retries (`algebra.R:1194–1241,1453–1584`, `_algebra.py:669–829`). C already supplies fold checks, size tests and `xtx_rows_gram_sel` (`rows.c:2052–2163`). Python reverses selected operands to preserve the order of multiplication. |
| Exceptional output | R accepts completed overflow for an ordinary weighted primitive (`row_program.R:20`, `r/src/tiles.c:289–291`). Python `_core.c:3607–3608` reduces the three statuses to success or failure, so ordinary Python can recompute via another algorithm. Prepared evaluation rejects overflow in both. |

Ordinary SQL uses backend moments (`remote.R:1357–1394`, `_remote.py:210–211,277–290`). Prepared DuckDB uses `sqltext.c:1222`. Preserve SQL source alignment, missing-value rules and factor aggregation independently of local memory choices.

## Proposed change and deletion order

1. Extract the contraction choice inside `reduce_rows` into one internal C function. Give it the two operand slots, weight source (unit, supplied or computed), grouping, memory budget and validation state. Return a route and workspace size. Share it between single primitives and multi-output programs. Centralize retries in C. Preserve completed overflow separately from decline through both bindings. A host may choose how to report that result.
2. Once full products agree, remove the route ladder in `_ops.contraction`, the duplicate dense retry in `_rows.dense_weighted_gram`, and competing full-product choices in `Design._gram`, `_algebra._cross` and `xtx_gram_matrix`. Retain packed numeric and factor moment kernels only where they satisfy the same range and cancellation tests. Keep R's bounded NA payload repair.
3. For ordinary views, pass ordered scales, component designs, repeated column indices and optional group selection to C using the existing joint-row descriptors. Move fold and partition decisions before deleting `xtx_sel_pays`, `_sel_pays` and host partition loops. Preserve zero for excluded rows in ordinary one-based codes. Prepared codes start at zero. Never allocate a full parent Gram to answer a small selection.

## Acceptance checks

Compare the chosen route and values across both spellings, both languages and prepared output masks. Include equal-width distinct designs, borrowed and owned matrices, composite numeric formulas, factors with slopes, nonindicator contrasts, repeated subsets, empty groups and masked values. Check exact symmetry only for identical operands. Exercise signed cancellation, subnormal weights and one overflowing cell beside a finite cell against independent wide references. Require bounded scratch, stable results under output selection and no fallback to weaker arithmetic merely because a second output was requested.
