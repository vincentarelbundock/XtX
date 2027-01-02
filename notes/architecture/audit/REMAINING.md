# Remaining duplication after retirement

**Share equivalent reductions before execution and exploit the structure
of interactions.** Both C tile interfaces still have live callers.
See [the five follow-up probes](NEXT.md) for measurements and priorities.

Static review through `1086f9fa` against main at `4f94fb5e`.
Using the [inventory](inventory.py) file selection on `git diff --numstat`,
maintained source changed by −722 lines in C, −1,768 in R and −947 in
Python, including native adapters and excluding synchronized copies.
The net change is −3,437 lines. The
[retirement tally](RETIREMENT.md) of −4,439 describes an earlier build.
Within C, deleting `fuse.c` saved 1,459 lines, `plan.c` shrank by 589 and
`tiles.c` grew by 1,083.

## Where the paths meet

* R `prepared_function.R` and Python `_prepared.py` handle language rules
  and resolve names. Both emit records for `c/src/plan.c:xtx_plan`.
  Ordinary primitive templates also call this compiler. The old block
  scheduler, SQL text merger, automatic compression recognizers and
  inverse tag discussed in [CORE.md](CORE.md) are gone. Results now use
  four integers. R's remaining `xtx_graph_*` names are native adapters.
* `row_program.R:xtx_run_rows` and `_plan.py:RowProgram.execute` select
  results and remap grouped operands. The local and DuckDB executors
  share `xtx_row_dependencies`. Local grouped outer products run again
  over the small grouped tables. SQL emits both stages in one statement.
  Neither requires a second source compiler.
* Ordinary algebra uses this route selectively. Trace a dense weighted
  self-product from `xtx_gram_matrix` or `_ops.contraction` through
  `xtx_reduce_rows`, `dense_reduction` and `xtx_tiles_collect`.
  Python's `_rows.dense_weighted_gram` calls the same primitive before
  falling back. Prepared evaluations reject nonfinite results. Ordinary
  R can accept `XTX_ROW_OVERFLOW` for a weighted Gram, while Python's
  native bridge requires `XTX_ROW_OK` and can fall back to row algebra.

## Changes in order of confidence

1. **Removed the unused readiness query.** Commit `7fbd1588` deletes
   `xtx_remote_ready` and the associated branch in the deferred R resolver.
   Cells and column operations still need schema access without triggering
   layout discovery.
2. **Share equivalent prepared reductions after lowering.** Host interning
   recognizes identical syntax. For example, `crossprod(X, X * w)` and
   `crossprod(X, w * X)` create different multiplication records. Python
   has the same case with `w[:, None]` on either side. In `plan.c:reduction`
   both lower to identical left design, right design and weight slot,
   yet each appends a distinct result ID. Selecting both can run two
   weighted Grams. Map these triples to the first slot at compile time,
   keeping the name-to-slot mapping already used by both binders.
   Do this before execution, never by comparing arrays or reordering
   arithmetic. Check reversed output selection, independent writable
   Python results, grouped aliases and a single physical reduction in
   memory and SQL. Keep rank checks before sharing.
3. **Avoid redundant preparation for selected outputs.** Python
   `RowProgram.execute` converts every referenced input before C filters
   live instructions. A strided or masked dormant vector can still cost a
   full copy. R `xtx_bind_rows` converts every coefficient, and both SQL
   adapters construct all design projections. Expose the
   existing C dependency walk to the adapters and defer conversion only.
   Preserve input names, shapes, source alignment, row filters and the
   full program's panel boundaries. Compare a score alone with the same
   score selected from a large program. Count bytes copied and scans.
4. **Avoid repeated work inside joint local calls.** In `tiles.c`,
   `reduce_rows` can complete a supplied-weight dense Gram before
   `run_rows` evaluates an unrelated score. `evaluate_chunk` still visits
   the Gram's input and can rescan it for finiteness. Profile this case
   before adding logic. If worthwhile, recompute liveness for unfinished
   roots only, retaining shared operands and the original block size.
   Verify cancellation, signed weights, masked nonfinite intermediates,
   wide retries and equality with separate calls.

## Why the product regressions deserve separate treatment

The [matched audit](../study/branch-comparison.md) measures calls with a
single response and a positive weight vector. These are observations about
the code paths. Isolating the cost of each mechanism requires profiling.

* **Interactions.** Main's structured Gram groups products by factor and
  numeric inputs. For `~ x * f` it can reuse level totals of w, wx and wx².
  The current `tiles.c:pair_size` compresses a term paired with itself.
  The factor and its slope are distinct terms even when both use exactly
  the same codes. In the 128-column case, a partitioned intercept leaves
  a 64 × 63 rectangle with only 63 possible nonzero entries. A sum and
  correction per cell occupy 129,024 bytes per worker with 16-byte long
  doubles. The scan updates only the relevant pair, but allocation,
  clearing and merging cover the rectangle. Prove identical code and
  contrast mappings before compressing it. Check omitted levels, custom
  contrasts, different factors with equal cardinality, signed weights,
  and output selection. Preserve the arithmetic order.
* **Scores.** In both bindings, `contract.c` and the row primitives now
  use compensated sums and range checks. The dense Python path can use
  `packed_score` to retain product residuals as well. Main can send that
  score to NumPy and use direct double sums for structured designs.
  Reverting would jeopardize recovery of a unit between opposite large
  terms. This cost is present even with just one output.
* **Dense Grams.** Main's Python scaled right operand could fall through
  to a row-by-row selected product. The new `_ops.contraction` recognizes
  a shared design and calls the tiled symmetric update with cancellation
  checks. This improvement is available to ordinary operations.

## Boundaries to retain

The callback collector serves the installed R `xtx_eval_v4` interface,
the Gram operator, dense quadratics and weighted updates. The programmable
loop handles several designs and separately selectable reductions.
`contract.c:row_scores` constructs small instruction records directly but
uses the same reducer. Keep the packed numeric multi-response path and
the structured and selected-row fallbacks for contrasts, combinations,
range and missing values. Host matrix recognition also permits borrowing
a single numeric block when structured bounds fail. The C view alone
cannot rescue a design already rejected by a host. Require matched
ordinary and joint timings, peak memory and numerical checks before
replacing any of these paths.
