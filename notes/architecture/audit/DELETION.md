# What the consolidation removed

**Stop adding machinery and measure this version.** There is now one
place to decide how an eligible local cross-product is accumulated.
The largest remaining uncertainty is whether the cheaper setup and
smaller factor layouts pay for the stronger arithmetic and the work
of gathering rows. Earlier benchmark runs cannot answer that.

## A maintenance check

Take a weighted cross-product of selected columns with repeats. A reader
should be able to trace it with three questions.

1. **Which columns and rows?** [R](../../../r/R/algebra.R) and
   [Python](../../../python/src/XtX/_algebra.py) check the public arguments,
   resolve operands and remember output names, positions and group order.
2. **What does one row contain?** [rows.c](../../../c/src/rows.c) gives
   a selected operand its logical width. A numeric selection can point at
   its source columns. A structured selection can omit whole unused terms
   and copy an entry to each of its requested positions. One whole-row
   multiplier can supply the weight. Two scaled operands supply separately
   rounded entries.
3. **How is the answer accumulated?** [reduce.c](../../../c/src/reduce.c)
   chooses the eligible implementation. It also supplies the checked
   fallback and exact replay. A new column representation should need a
   reader. It should not need another implementation of the sum.

Prepared functions enter this path with reduction records and explicit
operands. Equal records can use the same output slot. Different records
can still share a projection, a row expression or decoding of a factor.
Deleting duplicate results alone would leave those savings on the table.

## Deletions and their replacements

| Retired machinery | Responsibility today |
| --- | --- |
| R block rewriting and graph capture, Python recording and deferred evaluation, C fusion scheduler | Ordinary calls run at once. Restricted functions compile through [plan.c](../../../c/src/plan.c). The caller chooses a binding and the desired outputs. |
| Separate recognition of equivalent reductions | C assigns result slots after checking order, shape and the weight instruction. The hosts preserve requested names and independently writable results. |
| Per-host rules choosing a full product or a selected block, including the group-size rule | Selections describe input columns. Group membership describes rows. The reducer limits temporary cells and handles wider outputs in strips. |
| Standalone structured Gram and diagonal schedulers, duplicate native entry points, separate selected double accumulators | Product records and the shared row reader. A Gram diagonal accumulates one cell per column. It never needs the full square. |
| Multiplying two row scales together with explicit weights in an extra native routine | Form the two operand entries independently and retain the original weight. A checked reduction cannot restore bits lost before it starts. |
| Wide retries of complete local product schedules | A fast result needs evidence. Ambiguous dense cells get a compensated dot product and uncertain cells can replay original products into integer accumulators. |
| Separate R grouped sums for dense scaled terms and summed combinations | A single grouping and a list of groupings use the same operation. Sum completed entries. For signed Python means, the denominator uses a checked sum too. |
| Persisted data-dependent graph state | Keep operation instructions and optional layout offsets. Recheck the live structure and numeric eligibility. Rebuild derived native state after serialization. |

At `b60f751b`, relative to the PR fork `bcdb4323`, the maintained
production files gained 9,690 lines and lost 13,319, a net decrease of
3,629. Relative to the later comparison point `4f94fb5e`, the net
decrease was 3,354 lines. The latest storage and product pass since
`cfd40bf8` removed 1,358 net lines on this basis. Compared with the last measured revision
`f63ca050`, the combined changes added 83 net lines. These are physical
diff lines in C, headers, R and Python files immediately inside
`c/src`, `c/include`, `r/R`, `r/src`, `r/inst/include` and
`python/src/XtX`. They exclude synchronized copies, tests and docs.
The counts include comments. A shorter diff alone cannot show whether
a numerical implementation is trustworthy.

## What still looks duplicated

| Code | Decision |
| --- | --- |
| R and Python front ends | Keep host-specific argument, broadcasting, formula, missingness and label semantics. A new reduction should lower to the same C operation in both. |
| Mapped panels and general row readers | Keep both. The second can represent general contrasts, exceptional entries and combinations. It also supplies original operands for numerical replay. Check both against an independent expansion. |
| Streaming tile callbacks and the structured contraction tables | Keep the parts used by the [installed callback](../../../r/inst/include/xtx_tiles.h). Its weights arrive incrementally. [Database assembly](../../../c/src/assemble.c) also uses the term contraction. Removing these today would remove live capabilities. |
| Ordinary SQL and prepared DuckDB rendering | They support different sources and expressions. SQL staging, grouping and missing rows are semantic decisions. Do not reconstruct a text merger. |
| Grouped statistics and Gram operators | Specialized broadcast, frequency counts and a matrix-free product have different output contracts. The latter still has its own accumulation. Require an accuracy and memory comparison before replacing it with explicit products. |
| QR and quadratic diagonals | QR needs a stability argument for an entire solve. A quadratic diagonal is a sum of triples per row. Its dense projection and compressed tables need a bound or a checked row calculation before they can claim the same accuracy target. |

## Decisions that still need evidence

- **Nested scales.** A value of `2^600` scaled twice by `2^-600` gives
  `2^-600` in sequence. Folding the two scales first gives zero. Both
  languages can still fold scales before the common reader sees them.
- **Quadratic diagonals.** For a row of three ones and a matrix with
  first column `(2^60, 1, -2^60)` and other columns zero, the exact
  result is one. A rounded inner projection can lose it. A separate
  [R fixture](../../../r/inst/tinytest/test_subcols.R) follows dense
  arithmetic when finite products overflow and cancel. Prefer zero for
  that finite cancellation if the contract changes. Preserve genuine
  nonfinite inputs. This decision concerns `diag(X V X')`. The diagonal
  of `X' W X` already uses the common reduction.
- **Repeated selections.** An exactly symmetric weighted result can
  still have duplicate columns differing by one rounding unit. Compare
  the selection of values `(3, 5, 3)` with weight `0.1` to slicing a
  complete product. Decide whether identical copies are required.
- **Memory.** R can promote a whole integer or logical input when taking
  a Gram diagonal. Include this conversion in peak memory. In the row
  reader, the remaining single-use callback and unused entry bounds can
  be removed when that code next changes.

## Stop line

The source now has enough structure to compare a one-shot operation and
a reusable program without adding another scheduling layer. The next
decision needs the following evidence.

- Independently expand the same columns in R, Python and DuckDB. Include
  different partitions of equal size, absent levels, repeated columns,
  reordered rows, restored data and mutation of borrowed inputs.
- Use exact references for cancellation, range loss and output selection.
  Compare direct, selected and grouped results, including one deliberately
  nonfinite cell next to a finite residual. Keep the distinction between
  a represented design entry and a product of several scales.
- Separate construction plus one operation, reuse of a validated binding,
  and complete fits including line searches. Measure retained and peak
  memory, worker counts and frequency of exact replay. Include narrow
  selections of wide designs, dense multiresponse scores, and the large
  interaction models. The retired code included packed panels, automatic
  pre-sums and per-group shortcuts. Their performance effect is unknown.

[Storage status](../SPEC-design_matrix_metadata.md) and
[the numerical target](../ARITHMETIC.md) describe what this comparison
must establish. The implementation after `f63ca050` has received source
review only. No build, tests or benchmarks were run for this pass.
