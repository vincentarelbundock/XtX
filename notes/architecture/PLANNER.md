# From a function to a result

XtX compiles a fixed set of mathematical expressions. It never needs to
discover whether the caller is about to read a result. Ordinary calls run
through dispatch. A prepared call specifies all the answers it wants up
front. The two routes can share a kernel without requiring every operation
to be compiled at the call site.

## Trace a weighted product

1. For a prepared function write `crossprod(X, X * w)` in R or
   `X.T @ (w[:, None] * X)` in Python. The
   [R reader](../../r/R/prepared_function.R) and
   [Python reader](../../python/src/XtX/_prepared.py) check the function
   without running it. Coefficients, row inputs and designs are explicit.
   Constants and operations with identical ordered operands receive the
   same numbers. The Python column operation changes the rank used for
   checking broadcasting. It doesn't allocate a column.
2. The readers submit integer references to [xtx_plan](../../c/src/plan.c).
   Negative references identify declared inputs. Nonnegative references
   identify earlier operations. A product of a transposed design with a
   scaled design becomes a reduction with two design indices and the
   instruction for the weight. Both indices can name the same design.
   A plain transpose product has no right design. A sum has neither.
   No predictor is required. After rank checks, C gives equal ordered
   design indices and the same weight instruction one result slot. This
   works even when the source expressions differ. It never reorders
   arithmetic or compares input values to find duplicates.
3. The [packet](../../c/include/xtx_core.h) contains input indices,
   one record per result and instructions. A result holds its source
   node, left and right design indices and root instruction. An instruction
   holds an opcode and up to two operands. Rank and logical type have
   already served their purpose in compilation. The bindings map the
   caller's output names onto records. Two names can refer to one result.
4. Binding supplies concrete data, dimensions and optional group keys.
   The [R executor](../../r/R/row_program.R) and
   [Python executor](../../python/src/XtX/_plan.py) select results for
   this call. A grouped outer product first selects just the grouped
   results it needs. The shared dependency walk marks live instructions
   and inputs. Dormant columns need no conversion or SQL projection.
   All declared DuckDB sources still have to identify the same rows.
5. In memory, [route_product](../../c/src/reduce.c) chooses a kernel for
   each reduction. Dense self-products use [tiles](../../c/src/tiles.c)
   when possible. Terms with the same factor codes and level map share a
   decoder. An indicator and a slope on that factor can only overlap on
   the diagonal. Equal moments can then share a compensated accumulator
   within the product. Other layouts can use general indexed rows.
   Several reductions may also share the same prediction or row expression.
6. On DuckDB the [R adapter](../../r/R/row_sql.R) and
   [Python adapter](../../python/src/XtX/_row_sql.py) bind columns of one
   source. [xtx_rows_sql](../../c/src/sqltext.c) renders the active
   expressions and reductions together. With `then`, an outer aggregation
   consumes grouped scores before rows leave the database. The database
   chooses its physical plan and summation order.

## What ordinary calls share

Only prepared functions call [xtx_plan](../../c/src/plan.c). An ordinary
call already identifies the operation. For example, a grouped column sum
binds the design, group codes and an implicit unit response. A prepared
score with the same inputs reaches the same local reduction.

| Decision | Owner |
| --- | --- |
| Resolve argument order, row alignment, groups, labels and requested columns | [R algebra](../../r/R/algebra.R) and [Python algebra](../../python/src/XtX/_algebra.py) |
| Bind host buffers, keep them alive and allocate the host result | [R binding](../../r/src/kernels.c) and [Python binding](../../python/src/XtX/_core.c) |
| Retain selection order and repeats, resolve scale order and determine symmetry | [Row views](../../c/src/rows.c) |
| Determine the result dimensions from a reduction record | [xtx_result_shape](../../c/include/xtx_core.h) |
| Choose a kernel, size its temporary storage, accumulate and retry uncertain cells | [Local reducer](../../c/src/reduce.c) |

For Grams, follow `xtx_gram_sel` in R or `_gram_sel` in Python to
`xtx_rows_gram_sel`. For projections and quadratic forms, each operation
has one C entry point for full columns, selected columns or representative
rows. Both hosts preserve repeated columns as distinct coefficient positions.
[Python](../../python/src/XtX/_rows.py) can convert borrowed data in panels.
The first panel supplies the output rank and trailing dimensions.

Two ordinary adapters construct reduction records directly. They differ
in what to do when the reducer declines work.

* `xtx_reduce_columns` returns the number of completed response columns.
  The row reader handles the remaining columns.
* `ordinary_product` describes a score, Gram or Gram diagonal with one
  record. If a nonfinite operand makes omitted zeros significant, it
  retries with explicit entries in the original scale order. A diagonal
  uses the storage of a score and multiplies each entry twice.

The reducer keeps the number of output cells per group separate from
the number of temporary accumulators. For example, an indicator’s sum
and its sum of squares can share one moment in a Gram with an intercept.
Ordinary products preserve finite neighbors of an overflow. Prepared
calculations require finite results.

A prepared binding can also reuse [structural offsets](SPEC-design_matrix_metadata.md)
for an eligible pair of inputs. Optional offsets contain no numeric answers.
The [arithmetic target](ARITHMETIC.md) starts after the inputs are formed.

Ordinary dispatch still owns matrix shapes, labels, missing values,
subsets, sparse formats and generic host semantics. It can use specialized
kernels directly. Ordinary SQL also supports sources and operations that
the prepared DuckDB renderer cannot express. Two independent calls send
independent statements. Neither path reparses SQL to combine statements.

## What changed for callers

See the [migration and measurements](audit/RETIREMENT.md) and the
[examples](README.md). For the previous scheduler, block adapters, packet
format and experiments, consult the
[pre-removal description](https://github.com/vincentarelbundock/XtX/blob/77166d73/notes/architecture/PLANNER.md).
