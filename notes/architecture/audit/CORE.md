# Deletion audit of the compiler, kernels and native bindings

Scope is the branch at `da3c1a3c`, relative to main at `4f94fb5e` and
the start of this review at `831b667e`. Use [inventory.py](inventory.py)
from the root to repeat the counts. The counts include comments, bindings
and the installed R header. They exclude synced copies, generated files,
experiments, tests and the site. Independent copies of C sources in the
two package trees would count the same edit three times.

| Physical lines | main | Before review | Reviewed draft | Since main |
| --- | ---: | ---: | ---: | ---: |
| C sources and headers | 19,624 | 18,608 | 18,702 | −922 |
| R and its native adapter | 24,520 | 23,989 | 23,827 | −693 |
| Python and its native adapter | 16,140 | 16,558 | 16,499 | +359 |
| Total | 60,284 | 59,155 | 59,028 | −1,256 |

This review removed **983** implementation lines and added **856**.
The net reduction of 127 lines includes two new public functions in each host,
stronger arithmetic and result sharing. The overall 2.1% reduction relative
to main is modest. The main benefit is having fewer places that have to agree about
rank, selection and rounding.

## What was deleted and where it went

| Old machinery | Fate | Why it is safe or conditional |
| --- | --- | --- |
| Main's 1,459-line `c/src/fuse.c` | Already deleted before this audit | The old SQL text merger has no place after separate calls. A prepared query is emitted directly from its selected operations. Dynamic SQL grouping is still distinct. |
| R block rewriting, 699 lines in `fuse_block.R` on main | Replaced before this audit by a restricted scope and grammar, now 128 lines | This was a contract change. The remaining syntax checks also serve prepared functions. |
| Python `_tiled.py` and R `design_eval.R` | Already gone | Do not restore a second way to encode row instructions. |
| Private prepared aliases, scripts probing retired bytecode | Deleted or migrated | All supported callers now name `design_compile` and `design_prepare`. Historical runs refer to earlier revisions. |
| Local matrix and transpose implementations | Combined in Python | A single rank, selection and product interface delegates to representation-specific kernels. [Python analysis](Python.md). |
| Summary methods, argument recovery, duplicate bounds and graph walks | Combined in R | A single finite-entry check avoids treating an overflowing sum as an infinite entry. [R analysis](R.md). |
| Two copies of process and OpenMP checks | Combined in `c/src/rows.c` | Each native library keeps its own load PID. The R post-fork notification can still invalidate its owner. |
| `xtx_cm_nrow` | Removed from `modelmatrix.c` and `xtx.h` | No caller, table registration, installed header or external entry point found. Column count remains in use. |
| Repeated prepared result computation | Removed for identical numbered operands and operations | Preserve order, different names and independent writable Python arrays. Keep the more restrictive rules for outside block values. |
| Different addition rules for a column, a matrix response and a column sum | One score per response in the C executor, including implicit ones | The exact R tests caught a difference between the first column of a matrix and the same vector alone. Both hosts now share the factor reduction. Numeric matrix products still use BLAS. |
| Per-panel layout dispatch in `run_rows` | Moved to binding each reduction in `reduce_rows` | One program can contain both mapped and general contractions. Each gets its own scratch layout and range handling. |

### Reachability checks

The inventory matched 373 named C definitions before removing
`xtx_cm_nrow`. None of the remaining 372 was a single occurrence.
The scan counts tokens and can miss pointer returns, generated definitions,
macros and callers hidden behind registration. It flags candidates, never
proves their absence. I checked references in the core, both native
adapters, the installed header and the tests separately.

All 103 R routine names and 79 Python method names have a source or test
reference. R's `C_xtx_blas_state` and `C_xtx_c_sql_scan` appear only in
tests. The latter exposes the grouping-set planner to tests of ownership,
column numbering, masks and empty scans. Python has seven test hooks plus
the implicit pickle entry point. A reference to a bare name is weak evidence
for registration. The host audits traced the consumers. A build without
these test probes would need a separate way of testing the same core.

The 12-line duplicate scan initially flagged two pairs. The executable
one was the fork guard. The remaining pair consists of two public examples
in `_remote_columns.py`. Their answers differ. The scan cannot detect
equivalent dispatch written with different names and control flow.
That is why the manual host and kernel traces mattered.

## A maintenance exercise

Trace a weighted symmetric product on a plain, finite dense design.
This is a guide to current responsibilities, not a measured test with an
unfamiliar developer.

1. **R** recovers arguments in `algebra.R`. `xtx_gram_matrix` identifies
   the right-hand scale and checks design identity. `xtx_primitive` in
   `graph_plan.R` selects the weighted template. Python's `Transposed`
   in `_design.py` calls the common `crossprod` in `_algebra.py`.
   `_ops.contraction` recognizes the shared matrix behind a scaled view.
   The symmetric case calls `_gram` and `_rows.dense_weighted_gram`.
2. **Common program.** At load time `xtx_primitive_code` in `plan.c`
   compiles a graph with a multiply and transpose product. `split`
   and `reduction` resolve the scale and axes. Closed functions and live
   blocks also use this lowering. `emit` reuses typed instruction triples.
   `write_rows` serializes input references, six fields per result and
   the instruction triples. Hosts turn these into arrays.
3. **Selection and execution.** `xtx_run_rows` and `RowProgram.execute`
   select records, remap grouped inputs and choose a backend.
   `xtx_graph_tiles` and `_core.tile_expr` check host buffers and shapes.
   `xtx_row_dependencies` in `xtx_core.h` marks the active instructions.
   `reduce_rows` in `tiles.c` can call `dense_reduction` directly on the
   weights. A computed vector may instead be retained under the shared
   budget. `xtx_dense_weighted` calls the tile collector, using blocked
   DGEMM panels and one mirror when eligible. The dense unweighted
   self-product can use DSYRK. The general route
   covers cases declined by the dense calculation.
4. **SQL.** A prepared DuckDB evaluation goes through `row_sql.R` or
   `_row_sql.py` to `xtx_rows_sql` in `sqltext.c`. It checks source
   identity, emits staged columns and assembles selected aggregates.
   The ordinary remote path can use sparse cell plans and other dialects.
   It does not use the local BLAS strategy.

The trace spans too many files for a simple operation. A good next
change would make the Python ordinary scaled self-product select the
weighted primitive once without re-entering `crossprod`. First cover
scalar broadcasting, shared memory with distinct views, unusual strides,
scale folding, empty arrays and overflow. A cache identity alone cannot
establish identical numerical operands. The same exercise for a new row
operation currently requires a C identifier, arity, arithmetic and finiteness
rule, two syntax readers, a SQL spelling or refusal and tests. Centralize
metadata such as arity and domain in one place. Keep host name resolution
and dialect semantics in their adapters.

## Apparent duplicates that are still live

**Two tile interfaces.** `xtx_tiles_collect` accepts a callback, optional
offset, gradient, curvature and quadratic buffers. R registers
`xtx_eval_v4` as a C callable in `r/src/init.c` and publishes
`r/inst/include/xtx_tiles.h`. `r/src/tiles.c` also supplies the Gram
operator. The structured product in `contract.c` and row products in
`rows.c` use `xtx_tiles_product` and `xtx_tiles_many`. The dense weighted
primitive calls the collector itself. The row-program executor supports
multiple inputs and reductions. Deleting the older half of `tiles.c`
would break active paths including the new one. Extract only the shared
dense update and panel traversal when there is a real second consumer.

**Structured contractions.** `structured.c`, `cells.c` and `contract.c`
retain algorithms for moments, indicators and multi-column operands.
`rows.c` handles selected columns, combinations of designs and general
contrasts, including products whose missing values or overflow must
remain observable. A dense expansion, an unguarded scale fold or a
change to double sums is not an equivalent replacement. The
[rejected experiments](../moments/README.md) are useful negative controls.

**The misleading filename.** `r/src/fused.c` has no open-plan executor.
Its four functions implement conditional values, NaN handling, ownership
of variables and unused levels. See `primitives.R`, `design_matrix.R`,
`storage.R` and `frame.R`. Renaming it is low priority.

**Pre- and post-snapshot APIs.** The private owning helpers permit
several functions to reuse one data snapshot. The public binder permits
one computation to use several data sets. These are different amortization
axes. A second public lifecycle is unnecessary until binding measurements
justify it. Do not keep pointers to mutable arrays or discard the checks
on host-supplied buffers to save a copy.

**The inverse operation.** `XTX_OP_INVERSE` is not a C inverse kernel.
It identifies an otherwise opaque host computation for reuse. Removing
the tag alone loses sharing for pure inverses on previous results. A
shared inverse still differs from solving against a right hand side.
Keep the latter in the host.

## Predicted deletion boundary

The six R files `graph`, `graph_plan`, `fuse`, `fuse_block`,
`graph_compress` and `explain` and the corresponding five Python files
total **2,983** lines. Adding host cell-Gram and group-transform files
brings this to **3,252**. These are review surfaces. They contain public
documentation and code used by closed programs. They exclude graph hooks
spread across other classes. A claim that deleting a public name removes
all these lines would be misleading.

* Keep the graph builder, typed operands, result records and row compiler.
  In R move `xtx_statements` and `xtx_trusted_binding` out of the block
  file. In Python keep `GraphBuilder`, `RowProgram` and the primitive
  table. Break their imports of dynamic graph types before removal.
* Delete only the dynamic parts of `plan.c` once no host requests them.
  The main targets are `dependencies` for open plans, `schedule`,
  `plan_constants`, `plan_counts`, `plan_steps`, stage probing, the
  `state` and `over` arrays and the fallback packet. Keep `read_graph`,
  `compile`, `reduction`, result validation and closed-program limits.
  Never drop dependency selection in the executor.
* The two explicit compression readers alone account for 612 lines.
  They parse polynomial cell moments in two hosts. A single analysis of
  the compiled operations could replace part of both. Do not delete the
  parts that bind sources or decode host-specific factor layouts.
* Reuse the existing R and Python test inventories and the golden plans.
  **57 R test files, 47 Python test files and 11 site sources** mention
  the old interface. Some mentions are only examples or negative checks.
  Classify them by required behavior before treating any as obsolete.

See the [replacement plan](FUSION.md) for the order of work and the cases
that would block deletion. No measured reduction in maintenance time is
claimed.
