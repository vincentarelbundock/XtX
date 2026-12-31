# One compiler for blocks and prepared functions

**Draft public API.** A prepared function compiles before it has data.
Its argument names and reductions describe the calculation. Binding
supplies the designs and fixed columns and selects local execution or
DuckDB. A call supplies coefficient vectors, any varying row inputs and
the requested output names. The [examples](README.md) reuse the same
compiled function across both backends.

## Where to look

1. The R and Python syntax readers check an ordinary function without
   invoking it. They emit numbered operations using the block planner's
   vocabulary. Both callers use the same graph builder in each host.
   [R](../../r/R/graph_plan.R) and [Python](../../python/src/XtX/_plan.py)
   each own input numbering, operation reuse, and submission to C. They
   map user names to input slots and result nodes.
2. Both call `xtx_plan` in [plan.c](../../c/src/plan.c) with the same
   input descriptors. A null state means all declared reductions must fit
   in a single step. `read_graph` checks that operands point
   to earlier operations or valid inputs. Blocks discover eligible work
   while scheduling. Prepared functions declare the available reductions
   once and use placeholder dimensions until binding.
3. `reduction` identifies reductions from their operands. A product
   with a scaled design can be a symmetric Gram or a rectangular block
   between two designs. The compiler walks the dependencies and assigns
   instruction slots. An `ETA` instruction names both the design and the
   coefficient vector for a projection.
4. The host maps each selected output to its reduction record. Identical
   reductions on the same numbered operands in a prepared function share
   one record. The host restores requested names, order and independently
   writable arrays. Local execution and SQL rendering consume the same
   instructions and records.

The library also compiles a small set of ordinary operations in
`xtx_primitive_code` at load time. The hosts bind values to the resulting
programs. This keeps the instruction layout out of ordinary dispatch.
For example, a weighted product begins in `xtx_gram` in R or
`_ops.contraction` in Python. Both choose a program by operand shape.
The same compiler lowers the scaling and transpose product whether
they come from that template or an estimator function.

For structured transpose products the C adapter can bind response columns
directly as a batch of score reductions. It passes their addresses to the
executor. The implicit ones column is a unit instruction. A batch can span
up to the instruction limit and the final batch can be shorter. Numeric
matrix products retain their packed BLAS route. A declined row product
retains the original moment contraction.

## Collections of reductions

A step holds a collection of reductions. Each record contains six fields in order.

| Field | Meaning |
|---|---|
| `resultNode` | Graph node that receives the answer |
| `leftDesignIndex` | Design on the left of a transpose product |
| `rightDesignIndex` | Design scaled by the row expression in a weighted product |
| `root` | Final instruction for the row expression |
| `ndim` | Rank of the row expression |
| `logical` | Whether the row expression is logical |

A sum needs no design, a score needs the left design, and a weighted
product needs both. For the [Gaussian example](README.md#gaussian-location-and-log-scale),
two projections feed six reductions. The signed mixed block uses the
first design on the left and the second on the right. The log likelihood
alone needs both projections and none of the matrix accumulators.

## Execution

In R, `xtx_run_rows` selects outputs and dispatches to local or DuckDB
execution. In Python, `RowProgram.execute` does the same. Both apply
the requested selection before choosing a backend. The C helper
`xtx_result_shape` determines native output dimensions in both bindings.

For local designs, one general executor evaluates the active instructions
and updates the selected reductions together. Prepared functions and
captured row programs use it even for a single design. The callback
kernels in [tiles.c](../../c/src/tiles.c) remain available. A direct
operation can supply a one-instruction program. A left index of −2
emits a row vector, while −1 sums it. A nonnegative index identifies
a design. Group codes select a contiguous result block per group.
Workers take contiguous chunks and combine partial results in chunk order.
The compiler records the axes, weight expression and output shape once.
The execution strategy follows from the bound inputs.

A check on a live sum, difference or product of two row vectors also
checks both inputs. Every NaN or infinity in either vector propagates to
that result. Other operations can hide an error, for example by raising
a NaN to the power zero. Their inputs must still be checked. A dormant
consumer never covers a check.

* For a validated mapped design, `column_panel` resolves one coefficient
  per active column of each term. `pair_size` gives the number of live
  cells for a pair. A self-product of mutually exclusive indicators needs
  a vector. With an intercept its diagonal already exists in another
  block. `column_product` updates packed cells and `column_cells` expands
  them into the final dense matrix. The same layout handles signed,
  rectangular contractions of two different mapped designs. Identity
  and first-level reference codes use a shift after checking the
  contrast map. Other maps use a lookup.
* Grouping, unsupported contrasts, mixed layouts requiring dense row
  gathering, and quadratic forms use the general row iterator. A mixed
  product can request general rows without changing how another
  contraction on the same factor design accumulates its result.
* The dense kernels can take a single instruction directly. Computed
  weights can also feed a separate dense update.

Numeric products accumulate in long double. For pure indicator cells
the worker can instead store a double sum and its accumulated TwoSum
residual in the same space. This requires 53-bit double arithmetic,
a 64-bit long double significand, enough space and no excess precision
during evaluation. At the last panel the worker widens the two parts separately.
The merge adds worker totals and their corrections before rounding. If either part overflows, the worker repeats just the
affected reductions in long double over its chunk. Other results keep
their original sums. See the [measurements](audit/PERFORMANCE.md).

A dense symmetric reduction can pass supplied weights directly to
`xtx_dense_weighted`. Computed weights use the same kernel after the
row pass, with a shared 256 MiB budget for retained vectors. The general
accumulator handles grouped products, vectors exceeding the budget and
exceptional dense results.

For a DuckDB binding, C's `xtx_rows_sql` renders the projections, row
expressions and selected reductions in one query against the common
source. The host supplies the source and column expressions and shapes
the returned aggregates. Binding several designs requires the same
connection, source and included rows. A single SQL statement describes
the requested work. DuckDB chooses its physical plan. SQL uses its own
aggregate arithmetic. The renderer serves prepared reductions and
opt-in DuckDB blocks. Use `options(xtx.sql_rows = TRUE)` in R or the
environment variable `XTX_SQL_ROWS=1` in Python for the block experiment.
The Python block path requires a common design object. For layouts that
need discovery, unsupported expressions and other databases, blocks
evaluate the operations through their ordinary host methods.
Execution errors propagate after query submission. The cancellation issue
in [the earlier measurements](PIPELINE.md) remains open.

## Cross-products over groups

Binding with `by` gives the first stage one result per group. An optional
`then` function names the grouped sums and scores it consumes and returns
named cross-products. A grouped sum supplies one column and a grouped
score supplies one column per coefficient. A grouped matrix has three
axes and cannot enter this stage.

The host maps a request for final outputs back to pairs of first-stage
results. For instance, in the [Gaussian example](README.md#gaussian-location-and-log-scale)
`G` needs only the location score while `H` needs both scores. Neither
requires the grouped Hessian blocks. Input pairs retain their order so
a rectangular block keeps its orientation.

Locally the same reduction executor runs a second time with one row per
group. In DuckDB, `xtx_rows_sql` groups the inner query and renders sums
of paired grouped columns in the outer query. Only the selected matrix
cells cross the database boundary. A binding without `then` returns the
group keys and selected grouped results directly.

## Scheduling blocks

A compiled function declares all its reductions at once. Only a live
block needs scheduling. The scheduler has retired the separate `gram`,
`predict`, `copy`, `drop`, `again` and `collect` actions.

For a live block, the compiler collects first-stage reductions by
row count. The execution backend checks the actual inputs, including
whether SQL operands share a source. A single backward walk discovers
live operations and checks whether a proposed pass would hide an
intermediate a caller needs. Such a pass stays with the host.

The core emits one list of remaining calls in dependency order. Both
hosts follow that list and resolve omitted dependencies recursively if
a row pass declines. Analysis executes the plan used for the report.
R preview still follows the host fallback for compiled rows.

The separate score step and its downloaded-score cache are gone.
Requesting both a grouped table and its product may now cost an extra
query. The scheduler still handles host calls, grouping metadata and
within-group constancy.

## Named calls and SQL generation

R named expressions and Python keyword callbacks in `design_fuse()`
run directly in argument order. An operation can use results already
computed by earlier arguments. For example, separate named calls for
a Gram matrix and a score issue their own queries even if both use
the same table and filter.

XtX no longer queues SQL strings for inspection and merging. Sharing
happens before SQL generation, when a single mathematical program
describes several reductions. This distinction also applies inside a
block. If two operations run separately, their statements stay separate.
The DuckDB block switches above affect only eligible captured programs.
They leave named evaluation unchanged.

## Ownership

Python binds the existing native design and validation result for owned
structured designs. Borrowed buffers still require snapshots.

R tracks ownership per column. During design construction it records
private copies already needed to materialize ALTREP variables. A replacement
shares ownership only when the column object is unchanged. At binding
`xtx_unwrap_vars` copies the remaining borrowed columns. The range cache
retains the converted numeric vectors used by the kernels. A validated
integer predictor can therefore bind without another conversion. Validation
remains lazy for ordinary designs. Raw matrices and fixed response vectors
can still require full copies. Use dynamic row inputs for changing responses.
See [ownership.R](ownership.R) for separate measurements of these costs.

## Capture boundary

In R, functions and braced blocks share the statement grammar in
[fuse_block.R](../../r/R/fuse_block.R). A block checks the calls, then
evaluates the original expression locally. Dispatch records operations.
Local bindings cover calls such as `plogis()` that would otherwise see
the environment representing a deferred result. The old machinery for
rewriting helpers and examining promises is gone. This narrows what
blocks can express. For example, put an iteration loop around a block
and write the algebra directly inside it.

A prepared function is inspected without executing its body. Python
still reads function source for preparation and captures live operations
inside a scope. These inputs differ in how they arrive at the builder.
Neither source reader schedules operations or selects a numerical kernel.

## Historical results through `59eff3f1`

The measurements below predate the single selectable step. The original
[C parity harness](../../tools/test-recipe.c) has since been migrated
to selected outputs of a common program.

In `45cbc404` we removed the separate C recipe source language, operation
name lookup, constant and label protocol, and independent routine for
pruning and renumbering instructions. Some of the former file's contents
moved into the planner. In `f8478c7c` we made the reductions independent
in blocks. In `59eff3f1` we made the traversal and its order common to
both entry points. The three changes together added 401 and removed 457
maintained production lines relative to `9ac8a120`. Across the whole
draft the net increase from `bcdb4323` is 1,307 lines. Counts include
the bindings and build changes, with the shared core counted once.

### What users gained in that prototype

A prepared function can compute weighted products, scores and sums from
supplied columns alone. It no longer needs a dummy coefficient argument.
See the [two examples](README.md#products-without-a-predictor).

Existing blocks can run a weighted Gram, a sum or both on tiles without
also requesting a score. This matters for an optimizer asking only for a
trial objective. The planner still leaves intermediates visible to other
consumers intact. The host can evaluate supported algebra that does not fit a tile pass.

### What the change cost

We timed existing blocks computing either the sum of `exp(Xb)` or a
weighted Gram with those same weights. The design has an intercept, one
numeric variable and a factor with 20 levels, on 200,000 rows. Each cell
shows median milliseconds in 31 rounds after two warm-ups. We alternated
outputs, checked every answer against a dense matrix and ran main
(`4f94fb5e`) and the draft (`59eff3f1`) in separate processes.

| Host | Threads | Sum on main → draft | Gram on main → draft |
|---|---:|---:|---:|
| R | 1 | 1.490 → 1.087 | 2.238 → 1.627 |
| R | 4 | 1.434 → 0.423 | 1.787 → 0.631 |
| Python | 1 | 0.348 → 0.872 | 0.762 → 1.121 |
| Python | 4 | 0.331 → 0.464 | 0.627 → 0.601 |

All scaled errors were below 1.9 × 10⁻¹⁵. [Raw timings](roots.tsv)
include every measured call. To repeat the comparison, load each build
separately as in the [comparison instructions](COMPARISON.md#reproduction).
Set `BUILD` to the loaded revision and run [roots.R](roots.R) and
[roots.py](roots.py) separately inside the thread loop.

The results show why the compiler and the execution choice should be
separate. The new path saved time in R. In Python the scalar-only
calculation took 2.5 times as long at one thread. NumPy's array math
is one plausible reason. This comparison changes the entire build
and does not isolate the cause. The experimental branch still selects
the tiled path for these cases. A decision to use it by default needs
further evidence.

### Scope of verification for that prototype

The focused checks covered 1,035 R results and 135 Python tests. Both
languages verified the exact requested outputs on dense and factor
designs and checked that a tiled pass actually ran. Sanitizer checks
covered the common compiler and 35,000 generated planner graphs.
Cross-language checks covered 532 entries per thread count. Logistic
and Poisson optimization kept their iteration and rejection counts,
with maximum scaled differences below 3.2 × 10⁻¹⁴.

The [fuller measurements and suite counts](CONSOLIDATION.md) predate
this compiler change. We did not repeat the full suites or the large
fit timing grid on this revision.

## Earlier verification

The [focused checks and limitations](PIPELINE.md) predate the new
`then` interface. They do not verify the second stage. In particular,
the Gaussian location and log-scale checks cover both scores and all
three Hessian blocks using independent finite differences.
