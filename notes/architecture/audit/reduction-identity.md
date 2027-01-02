# One execution per distinct reduction

**Let C decide which lowered reductions are identical. Keep output names and
selection in each host.** This is a small compiler change with a narrow
benefit. Exact source repeats already share work. No speedup is expected
for the common case of one score and one Gram. This assessment is a static
trace at `1086f9fa`. See the [shared-slot control](NEXT.md#1-share-reductions-after-compilation) for measurements.

## What escapes sharing

Consider returning both `crossprod(X, X * w)` and `crossprod(X, w * X)`
in R, or both `X.T @ (w[:, None] * X)` and `X.T @ (X * w[:, None])`
in Python. The ordered multiply records differ. The host readers
(`prepared_function.R:emit` and `_plan.py:GraphBuilder.emit`) assign
different source IDs. In `c/src/plan.c`, `reduction` extracts the right
design and the weight from either spelling. Both now have the same
ordered axes and the same instruction root. Today both append a record.
Selecting both can run the dense weighted kernel twice or request two
blocks of SQL result columns. A single query would still hide this
duplication. Two separate ordinary calls remain independent.

## Smallest change I would ship

1. Leave parsing, rank checks and the limit on submitted reduction records
   unchanged. At the end of `xtx_plan`, before writing the packet, compact
   `p.results` in place in first-occurrence order. For each validated
   `(node, left, right, root)`, compare the last three integers with the
   retained records. Keep the first complete record and assign every
   source node the corresponding zero-based physical slot. At most 128
   records require at most 8,128 comparisons. Use field comparisons.
   No hash table, data scan or execution-time search is needed.
2. Add an optional `int *slot_by_node` output to the internal compiler
   declaration in `c/include/xtx_core.h`. Graph IDs can reach 511 even
   with one result. Allocate `XTX_GRAPH_MAX` entries, initialize unused
   entries to −1 and expose only initialized data. The map is needed only
   at compilation. Ordinary `xtx_primitive_code` passes NULL. Preserve the
   three counts, four-word result records, instruction triples and
   `XTX_PROGRAM_SIZE`. This also leaves hand-built score and retry
   records alone.
3. Return the packet and map as a pair from `r/src/remote.c:xtx_graph_plan`
   and `python/src/XtX/_core.c:py_plan`. Keep their argument counts and
   the separate primitive loaders. Protect the R objects during allocation
   and release partial Python results on error. Replace R's
   `match(outputs, code$results[1L, ])` with `slot_by_node[outputs + 1L] + 1L`.
   Replace Python's `program.outputs.index(node)` with `slot_by_node[node]`.
   Reject missing or out-of-range slots before indexing. Discard the map
   after constructing the named positions. A silent omission of duplicate
   records without the map would lose the second output name.

The first record's node ID still supports packet inspection and
`python/tests/test_tiled.py`. No changes to `xtx_reduce_rows`, SQL emission,
result shapes or dependency selection are required. Keep host interning
of constants and syntax. Removing it can exceed the raw graph limit for
currently valid functions and loses a distinction between literal slots
such as signed zeros if replaced by ordinary numeric equality. C's
`emit` still shares arithmetic instructions. Only the host searches for
the result position disappear. This is unlikely to cut total line count.

## Semantics that must survive

* Compare slots only **after** validation. A Python vector used as a
  weight without the column axis must still fail even if an earlier
  expression with the column axis lowered to that root. Preserve ordered
  axes, the sum and row-output sentinels, distinct input slots, signed
  zeros and operand order within arithmetic. Never match by buffer address
  or equality of bound data.
* `xtx_bind_rows` and `_OwnedRows._bind` already select distinct requested
  positions in request order and restore names. Keep that logic, the
  grouped keys prefix and `design_explain`'s logical labels. R uses
  copy-on-modify. Python copies every array when selected slots repeat,
  even unrelated results. A separate improvement could return the original
  for the first occurrence and copy only later occurrences. Preserve
  independent writable arrays, including views of SQL results.
* `xtx_group_products` and `_finish` compile the outer function with
  distinct formal designs. Two formal names may denote one inner score.
  `xtx_run_rows` and `RowProgram.products` already select that inner table
  once and renumber the outer axes for memory and DuckDB. Keep this
  remapping. Two **outer products** that coincide only after substitution
  remain separate in this proposal. If measurements justify it, reuse the
  same identity rule once at binding on the substituted pairs and compose
  the outer name map. Never identify independent formal designs at compile
  time.

## Evidence required before merging

* In `tools/fuzz-plan.c`, change `repeated_checks` from four records to
  three with slots `[0, 0, 1, 2]` for nodes 6 through 9. Retain distinct
  reversed additions and separate literal slots. The 128 repeated sums
  in `invalid_inputs` should yield one physical record, with the 129th
  submitted reduction still rejected. Test a result at graph ID 511,
  invalid ranks, mixed sums and maps, primitive packets and malformed
  input under sanitizers.
* In both languages inspect the compiled record count for reversed
  weight spelling, including a rectangular product. Check either name
  alone, both orders, interleaved unrelated outputs and an unselected
  invalid expression. Mutate one returned matrix and verify its sibling.
  Compare signed weights, cancellation and wide retries with a single
  reduction at one and four threads. Changing physical result count can
  change scratch allocation and retry routing.
* Check grouped sums and scores with aliased names consumed by `then`,
  selected outer products and grouped keys. On DuckDB check returned
  column count as well as statement count and values. For two names
  sharing one ungrouped Gram expect one block of p² numeric columns.
  Measure compile cost separately from repeated evaluations and include
  a no-duplicate control.
