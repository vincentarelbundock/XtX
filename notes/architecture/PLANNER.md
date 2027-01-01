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

The small table at the end of [plan.c](../../c/src/plan.c) builds common
single-operation programs with the same compiler. The bindings load them
once. For example, a weighted sum of a local design within one grouping
can execute the transpose program with group codes. The prepared score
and the ordinary score then use the same compensated arithmetic. This is
why the regression test for a unit residual belongs in both interfaces.

An ordinary full weighted product reaches the compiler's
primitive table through [xtx_gram_matrix](../../r/R/algebra.R) or
[_full_product](../../python/src/XtX/_algebra.py). These identify the
operands and scale. The same C function chooses between supplied and
computed weights, dense tiles, mapped terms and general accumulation for
a prepared function. The reducer can retry a product without replaying
unrelated products. It distinguishes a completed product with overflowing
cells from a decline. A prepared calculation requires finite results.
Ordinary calls can keep finite neighboring cells and fall back to the
host's arithmetic when missing values require it.

[Row views](../../c/src/rows.c) describe selections and combinations.
They can skip unused terms, preserve repeated positions and attach group
codes to the original rows. A Gram diagonal needs just the diagonal cells.
The same [reducer](../../c/src/reduce.c) chooses how to accumulate the
product. A prepared binding can also reuse [structural offsets](SPEC-design_matrix_metadata.md)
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
