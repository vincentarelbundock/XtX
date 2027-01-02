# Python execution audit

Keep ordinary matrix operators as the primary interface. Use `design_prepare`
or `design_compile` for repeated work. Keep the dynamic `design_fuse` context
for callers that need lazy operations, inspect plans or compress rows.
A keyword call to `design_fuse` evaluates named functions in dependency order.
It has no SQL scheduler.

## Consolidation in this pass

The local classes now inherit one implementation of shape, indexing,
scaling, arithmetic, reductions, transpose and product dispatch in
`python/src/XtX/_design.py`. The former `_Algebra` and
`TransposedAlgebra` classes are gone. `_LocalMatrix` owns the public
signatures and graph decorators. One `Transposed` handles all three local
matrix types. Matrix operands go through one vector/rank decision, and
`_algebra.crossprod` routes whole, rectangular, subset and grouped Grams.
Each representation still computes its own products.

* A plain design uses the existing vector primitive when eligible. The
  structured Gram and cross kernels retain their range and scale checks.
  The exceptional dense weighted path still calls the row-entry fallback.
* A combination forms a joint row before multiplication. Its column sums
  use its transpose product. Distributing a scale or expanding a difference
  into separate products can change cancellation and overflow.
* Subsets keep their handling of repeated columns, omitted nonfinite
  columns, and products small enough to avoid computing a full Gram.
  There is still a distinction between taking scaled rows for indexing
  and taking unscaled rows for the combination, QR and partition kernels.

The planner now sees one local transpose type. Three recognizers use the
same binding of `design_statistic`, with malformed live calls left to
ordinary evaluation. Preview and fallback read dependency numbers from
the captured records. This works because `GraphBuilder.record` appends
all references, including those in containers and keyword arguments.
Closing a scope releases its record list along with the builder.

Against `b659f136`, the eight Python files in this pass have **347 lines
added and 483 deleted**, a net reduction of 136. Much of the churn moves
existing method documentation. The count covers `_design`, `_algebra`,
`_diagonals`, `_graph`, `_plan`, `_cell_gram`, `_group_transform` and
`_explain`. It excludes simultaneous changes to the prepared API.

## Evidence and limits

I traced package exports in `__init__.py`, the Meson source list,
Formulaic proxy forwarding, decorators, dynamic operator dispatch and
the Python call sites across the repository. I compared parsed function
bodies and searched for external uses of the removed private symbols.
The native method table has 79 names including the design pickle hook.
Every module method has a caller. Seven are referenced only by tests.

| Hooks | Consumers |
| --- | --- |
| `accelerate_state`, `blas_threads` | `test_blas_threads.py` |
| `cpu_quota`, `min_chunk_rows` | `test_options.py` and kernel boundary tests |
| `in_range`, `needed_terms` | `test_quad_dispatch.py`, `test_algebra_fast.py` |
| `sql_is_column` | `test_remote_quoted_names.py` |

The repeated text near lines 878 and 944 of `_remote_columns.py` belongs
to the public `column_stack` and `where` examples. Each independently
creates a DuckDB table. Their data and answers differ. No execution
path can be deleted there. Several thin wrappers also have direct test
callers, including `_ops` in `test_contract.py`, `_rows` in
`test_scaled_rows.py` and `_algebra._core_design` in `test_algebra_fast.py`.

This audit is static. The coordinating run owns suite results. In
particular, check `test_algebra.py`, `test_gram_blocks.py`,
`test_numpy_protocol.py`, `test_fallback.py`, `test_plans.py` and
`test_explain.py`. Private type introspection can now see a different
transpose class for combinations and subsets. Public imports and matrix
operations remain available. No speed claim follows from the line count.

## Options for design_fuse

1. **Recommended now.** Keep the context as a dynamic front end to the
   shared row program. Leave arbitrary callbacks, control flow, unsupported
   operations and cached intermediates in Python. Keep the DuckDB block
   switch opt-in until cancellation and query cost have been checked.
   Never retry a submitted query on a different path.
2. **Smaller future API.** Move repeated model examples to prepared
   functions. Consider retiring named callbacks only after checking
   downstream uses. This removes little code because the keyword form
   already consists of signature validation and an ordered loop.
3. **Larger redesign.** Removing the whole context also removes lazy
   pruning of unused outputs, `compute`, SQL preview, grouped rewrites
   and explicit compression. The source compiler accepts a narrower
   language. Before replacing the context, measure how many real blocks
   fit it and establish alternatives for the remaining features.
   Counting every line in `_plan.py` as removable would overstate the
   savings because ordinary primitives and prepared functions use it too.

## Integration follow-up

Symmetric row-weighted factor products now use the compensated primitive. Numeric interaction formulas continue to use BLAS. The native adapter also sends multiple factor responses through the same reductions as a single score. See the [combined audit](README.md) for final suite results and the [retirement proposal](FUSION.md) for the longer-term API decision.
