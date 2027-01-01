# Select before converting inputs

At `1086f9fa`, asking for one result already skips the other reductions.
Use the same dependency information one step earlier, before preparing
input buffers and DuckDB projections. Keep the public call signature and
binding rules. See the [conversion probes](NEXT.md#4-apply-selection-before-moving-inputs).

## Trace

Consider a function returning `loss = sum(e * e)`, `score = crossprod(X, e)`
and `H = crossprod(Z, Z * w)`, with `e = drop(X %*% b) - y`. For loss
alone the numerical inputs are X, b and y. The rows of Z and the owner
of w can still determine whether the data align.

* R builds one program in `r/R/prepared_function.R`. In `r/R/prepared.R`,
  `xtx_bind_rows` checks dynamic arguments, coerces every coefficient to
  double, then resolves output labels and aliases. `xtx_run_rows` in
  `row_program.R` maps selected outer products to unique inner tables
  before subsetting result records. In `r/src/tiles.c`, `xtx_graph_tiles`
  requests pointers to every compact input. Even a dormant ALTREP vector
  can materialize here.
* Python's `_OwnedRows._bind` in `python/src/XtX/_prepared.py` selects
  labels and validates all supplied vectors. `RowProgram.products` and
  `execute` in `_plan.py` narrow the results, but `_row_operand` still
  makes all program inputs contiguous doubles and fills masks.
  `py_tile_expr` in `_core.c` acquires every buffer. A strided float32 w
  thus costs a full conversion for loss alone.
* `xtx_plan` in `c/src/plan.c` numbers operands across all reductions.
  `xtx_row_dependencies` in `c/include/xtx_core.h` validates all instructions
  and walks backwards from selected result roots. Both `reduce_rows` in
  `c/src/tiles.c` and `xtx_rows_sql` in `c/src/sqltext.c` already consume its
  live instruction and design masks. Only selected outputs get buffers.

## Smallest change

Extend that walk with a column mask. Mark operand a of a live INPUT and
operand b of a live ETA or QUAD. Expose these masks for a strict subset
of results after alias and `then` resolution. Keep native validation for
raw callers. Full requests and ordinary primitives need no extra call.
Do not maintain separate dependency walkers in the two languages.

Remove unconditional conversion of dormant inputs from the paths above.
Retain compact slot numbers and skip pointer extraction for a dormant slot.
Keep design descriptors, including the row-count anchor for a sum, and
the full instruction count and widths. `reduce_rows` deliberately uses
them to size blocks. Renumbering a smaller program can change cancellation,
retry decisions and rounding. Keep ownership and snapshot validation at
bind time. Keep checking all declared names, numeric vector types and row
lengths. Coefficient width and range checks in the local core apply to
live projections. Preserve current backend-specific checks, including R's
finite SQL coefficient requirement. Never drop live checks under a mask,
a zero weight or a comparison.

## DuckDB

In `r/R/row_sql.R` and `python/src/XtX/_row_sql.py`, keep source and
column validation separate from rendering. Keep the same connection,
source, grouping key, width limits and full set of participating filters
as today, including owners of dormant remote columns. The common
`row_source` code checks row membership with IS TRUE on each filter.
Equal counts or taking the intersection would silently change the sample.

Skip `xtx_p_columns` and `design_columns` and their lookup joins for
unused designs after those checks. Let the SQL adapter carry empty
projection lists only where the core confirms a dead design. Keep the
base source even when no design columns are read. Preserve one query,
the live finite checks before aggregation and the error on missing keys.

## Tests and measurement

1. In both prepared suites, use the example above with a negative column
   under `sqrt(w)` in H. Loss alone must succeed. H must fail. A missing
   argument or wrong local row length must still fail for loss. Test both
   fixed and dynamic w. Check requested order and independent writable
   Python arrays for aliases.
2. Extend the grouped `then` tests with two scores of different widths.
   Select a rectangular product while a third score would fail. Check
   exact agreement with the same output in a valid full request, including
   reversed selections and cancellation cases at each of one and four
   threads. Keep the existing dense reference tolerances.
3. In DuckDB give Z, then the remote w owner, equal counts but different
   row membership from X. Both must fail even for loss. With matching
   filters assert one aggregate query, no unused factor lookup, and the
   same result as the aligned dense sample. Include a sum-only selection.

For an allocation probe, bind once with one million rows and one column.
Use `w = np.ones(2*n, dtype=np.float32)[::2]` and a contiguous float64
control. Warm both, then compare repeated loss-only calls with all other
arguments identical. Count bytes at `_row_operand`, outside the timing
loop. A float64 copy of w alone is 8,000,000 bytes. In R use a compact
integer sequence for w and inspect materialization before and after a
loss-only call. Exclude construction, binding and the positive control
that requests H from the measurement.
