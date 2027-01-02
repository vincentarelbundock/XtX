# Design matrix structure and storage

A matrix describes **which columns exist**. A compiled function describes
**what to do with them**. Binding supplies the observations, checks the
operands and connects these two descriptions. Changing a coefficient
requires neither a new matrix nor a new function.

```text
design_matrix() or columns     design_compile()     design_groups()
   schema and storage            operations         optional keys
             └───────────────────────┼───────────────────┘
                                  binding
                                     ↓
                              selected outputs
                              ↙             ↘
                          local C          DuckDB
```

The [operation contracts](CONTRACTS.md) define the observable mathematical,
numerical and resource requirements for all representations.

Ordinary algebra runs immediately. A full weighted product can use the
same [execution decision](PLANNER.md) as a prepared product. Neither
requires a formula. The R and Python adapters resolve transformations,
contrasts, missing rows, column names and order. A dense input already
describes a complete block. The core needs no formula parser and cannot
infer shared factor membership from matching labels.

## What a design retains

| Layer | Contents | Lifetime |
| --- | --- | --- |
| Immutable schema | Input slots and widths, code domains, encodings, ordered products and output positions | Reusable while these definitions agree |
| Storage | Numerical buffers, code vectors, row order and ownership, or a database source and its filters | Specific to the bound observations |
| Derived information | Conversions, validation results, group counts, product layouts and requested factorizations | Valid only for the inputs on which each depends |

[R](../../r/src/modelmatrix.c) compiles sparse component references into
term templates on the sealed schema. [Binding](../../r/src/structured.c)
fills in pointers to the current columns. [Python](../../python/src/XtX/_structure.py)
stores ordered blocks with slots and immutable encoding tables. A schema
can outlive the data. A pointer into a column requires a live owner.

## One interaction, four blocks

Take a measurement `x` and a factor `f` with levels A, B and C. Use
A as the reference. The encoding gives A the pair (0, 0), B the pair
(1, 0) and C the pair (0, 1). The four blocks below describe `~ x * f`.
Build them directly with [R’s `design_blocks()`](../../r/R/blocks.R)
or [Python’s `from_blocks()`](../../python/src/XtX/_blocks.py). For both
indicator blocks, supply the same `codes` and select positions 2 and 3
in R or 1 and 2 in Python. Raw codes follow the same indexing convention.
A local `design_groups()` supplies its own level order in either language.

| Columns | Row definition | Row with x = 7 and f = C |
| --- | --- | --- |
| 1 | Constant | 1 |
| 2 | Measurement | 7 |
| 3–4 | Indicators B, C | 0, 1 |
| 5–6 | Measurement times each indicator | 0, 7 |

The row is `[1, 7, 0, 1, 0, 7]`. Its prediction is
`b₁ + 7b₂ + b₄ + 7b₆`. For finite entries and signed weights,
the product of column 3 with weighted column 6 is zero. Columns 3
and 5 contribute the same weighted sum of measurements in B as
columns 2 and 3. No dense indicator matrix is needed.

[The reducer](../../c/src/reduce.c) can decode membership once and
store only the diagonal of a pair of identical indicator maps. It can
also reuse a sum within one product when the level buckets, selected
rows, weights, ordered numerical operands and accumulation agree. The
optional lookup table must fit within the storage saved by compact
diagonals.

For finite entries a table of −1, 0 and 1 can activate several columns
per level. The reducer can accumulate by level or level pair, then
combine the sums **and their corrections** with the indicated signs.
Rounding each level sum to a double first can lose a residual.
A doubtful result gets exact replay from the original rows.
Other multipliers must round with each entry before reduction.
The general row path also covers tables whose support or storage
would exceed the budget.

For [QR](../../c/src/chol.c), write `Cⱼ` for column j. Replacing `x`
by `x − a` changes just three columns, to `C₂ − aC₁`, `C₅ − aC₃`
and `C₆ − aC₄`. This gives a triangular change of basis.
A sample may suggest the shift. Local and remote structured QR require
the column identities to hold over **every legal level**, including
absent levels. If the core cannot establish the transformation, it
declines the shift. Both local bindings also decline to center through
successive row scales. Intermediate rounding can change the basis
even if all final values are finite.

## Three separate questions about rows

1. **Are the observations aligned?** Local inputs must describe the same
   rows in the same order. Callers supply that guarantee for positional
   inputs. Grouped bindings reject conflicting selections of one source.
   Python also checks comparable row indexes. DuckDB requires compatible
   source relations and filters on the same connection.
2. **Is membership shared?** A [partition](../../c/include/xtx_core.h)
   assigns one code per row. During a call C requires the same pinned
   code buffer, length, code origin, domain and exclusion rule. A gather
   creates a new buffer. Never scan independent vectors looking for a
   match. Equal names, levels or counts supply no proof of membership.
3. **Do the codes produce the same columns?** Encodings can differ on
   one partition. Sharing a decoder permits separate maps. Identical
   one-hot maps over the full domain justify a diagonal of column pairs.
   Signed contrasts can share a diagonal of *level* pairs while producing
   a dense block of column products. A treatment map dropping only the first
   level aligns with the full natural order. In that pair, the full decoder
   selects the row's level, then the treatment column skips the first bucket.
   Reordered maps must match over their whole domain to share an axis.

A grouping acts like an indicator matrix G. Gᵀx sums within groups,
Gv broadcasts group values and GᵀH counts intersections. One local
`design_groups()` object can supply `by` for several aligned designs
and a plain matrix. The grouping fixes the order of returned keys and
values, including any retained empty levels. Broadcast must invert that
order. A reference level still belongs to a group even when every contrast
is zero. Missing keys are invalid for grouped sums. A selected group batch
can explicitly exclude rows using code zero.

Local grouped sums, means and indicator products (`crossprod(g, x)`
or `g.T @ x`) share the [checked reduction](ARITHMETIC.md#grouped-sums-and-means)
for finite inputs. A group containing 2⁶⁰, 1 and −2⁶⁰ has sum 1 and
mean ⅓. This applies to vectors, matrices and designs, including
reordered or repeated column selections.

Preserve membership, group order and labels independently of the order
of additions. At a fixed configuration, repeating a call or requesting
another output must preserve each existing result. Respect explicit
multiplication rounding and each host's missing and infinite values.
Variance, sparse crosstabs and SQL aggregates have separate contracts.

## Ownership and reuse

- **Borrowed buffers** can change between calls. Validate them on use
  and keep them stable during the call. A read-only view alone cannot
  rule out a writable alias.
- **Owned buffers** have private immutable values. Reuse their checks
  for the same buffer. An adjacent borrowed column prevents caching a
  whole-design conclusion but leaves private column checks usable.

[R storage](../../r/R/storage.R) protects model-frame columns and the
layout behind separate handles. Matrix predictors may remain borrowed.
A [dense snapshot](../../r/src/tiles.c) cached during binding belongs
to the live private slot holding the exact matrix. A restored frame
needs fresh checks. [Python storage](../../python/src/XtX/_storage.py)
shares immutable bytes and gives exported views their own array
descriptors. Local bindings,
QR and operators capture borrowed values they retain. `design_own()`
lets multiple bindings reuse that snapshot. A DuckDB binding references
a live source. Keep the source stable and its connection open.

[R `cbind()`](../../r/R/columns_matrix.R) and
[Python `XtX.column_stack()`](../../python/src/XtX/_blocks.py)
can retain encoded blocks alongside dense columns, including repeated
selections in caller order. An R sum of designs or a Python term whose
scales would change multiplication order can require dense entries.

| Change | Rule |
| --- | --- |
| Replace a column | Retain a compatible schema. Recheck changed buffers and rebuild dependent summaries. |
| Reorder or repeat rows | Carry the selection through all operands. Rebuild membership and row-dependent facts. |
| Change contrasts | Recheck the encoding, support and QR transformation even if column counts agree. |
| Restore a saved design | Reestablish ownership and validation before trusting cached numerical facts. |
| Select fewer outputs | Follow only the required expressions. Preserve arithmetic for each requested result. |

## What to compute on demand

Build structural references at construction. [Validation](../../c/src/structured.c)
records code ranges, finiteness, magnitude bounds and signed extrema.
Equal extrema prove that a nonempty finite buffer is constant up to
the sign of zero. A single range for a matrix cannot identify every
constant column. R converts integer predictors on first use and can
retain conversions for owned columns.

At local binding, [R](../../r/R/prepared.R) and
[Python](../../python/src/XtX/_prepared.py) trace the inputs reachable
from all selectable outputs, including through an optional `then` stage.
They check dimensions and row alignment even for unused designs. Only
reachable designs and fixed inputs need their values captured. A pure
sum can retain just the dimensions of its design. `design_own()` captures
all supplied inputs because the future calculation is unknown.
Simple group sums need no row lists. Build product layouts for requested
operations and compute factorizations explicitly.

Keep the general row representation when support is uncertain. A local
prepared binding still requires a supported layout and numerical range.
Skipping structural zeros must preserve the host's missing and infinite
value semantics. The [local arithmetic contract](ARITHMETIC.md) defines
the common target for local reductions and its limits. SQL and QR have
separate arithmetic.

## Reusing a layout

For a prepared product of mapped designs, the reducer can retain one
compact layout for that ordered pair of input slots. It creates the
entry when a product first qualifies. A grouped product uses the same
offsets within each group. A score alone needs no such entry.
The optional information is a list of accumulator offsets and the facts
needed to interpret it. It holds no rows, labels, weights, results or
addresses of data.

If the grouping and a factor share the exact partition, its level is
fixed within each group. A mapped score for `x:f` needs one accumulator
per group per worker, even with many contrast columns. The reducer
applies the group's map or signs when writing the full output. Only
the workspace shrinks. Equal group counts alone give no such reduction.

On every binding, the live columns establish which level orders and numeric
buffers are shared. The reducer numbers those equivalence classes in
column order. It compares the full sequence of local numbers, accumulator
widths, signed-table flags, intercept presence and reference-level
choices before using the offsets. Each call uses the current signs.
Row count, group count and thread budget can affect the reference-level
choice and how many accumulators fit in memory. The usual capacity
checks still apply on a hit. A different shape, insufficient
budget, failed optional allocation or a concurrent Python call can use
the ordinary calculation. Restoring a compiled function rebuilds the
cache on demand. Ordinary one-shot calls retain no pair table.

For the example above with 64 levels and 128 columns, the reduced
indicator and slope each have width 63. Under the sharing conditions,
the three scalar sums and three vectors of length 63 need **192
accumulator cells per worker**. When the intercept comes from a full
set of indicator totals, the count is 1 + 64 + 64 + 63. At three
binary64 numbers per cell this is 4,608 bytes. This count follows from
the layout. It excludes the output, scratch panels, offset tables and
exact replay. It says nothing about elapsed time. A grouped product or
a general contrast can require different storage.

## Status against the storage proposal

See the [measurement record](metadata/RESULTS.md) for revisions, runs
and limits. A matching answer alone cannot establish which kernel ran
or what it allocated.

| Acceptance criterion | Implementation and remaining limits |
| --- | --- |
| 1. Construct, project, apply signed weights and justify QR from blocks | Both direct constructors cover the example. An ordered list of factors can accompany numeric columns. Each factor supplies codes and its own positions, map or contrast table. The local mapped reducer decodes crossed indicators within each panel. General interactions use the row reader. |
| 2. Match independent dense values, labels and order in both languages and DuckDB | [Reference cases](metadata/REFERENCES.md) cover treatment, sum and mixed contrasts, absent levels and reordered rows. Python passes literal contrast specifications to Formulaic and checks retained values against declared levels. [DuckDB examples](../../python/tests/test_remote_contrasts.py) cover mixed interactions and unused ENUM levels. |
| 3. Same descriptors and constraints, same backend decision regardless of origin | The local reducer routes eligible ordinary and prepared products. [Instrumented calls](metadata/PROBES.md) matched across R, Python, direct blocks and formulas for treatment and sum contrasts. Host fallbacks and SQL still have separate entry conditions. |
| 4. Separate membership identity from encoding support | The mapped reducer checks partition identity separately from the map or signed supports. [R](../../r/inst/tinytest/test_signed_contrasts.R) and [Python](../../python/tests/test_signed_contrasts.py) include dense and cancellation references. Nonunit contrasts still require row arithmetic. |
| 5. Reuse compatible structure without stale row facts or mutable saved results | Local bindings capture reachable borrowed inputs and can reuse private buffer checks and layout offsets. R replacement can retain the schema and symbolic QR proof while recomputing shifts. Signed extrema describe finite numeric buffers checked by the structured scan. Arbitrary constant columns still lack a general compact representation. |
| 6. Separate construction plus one operation from repeated use and count retained and temporary memory | [Profiling](metadata/PROFILING.md) separates these workloads. Host retention estimates omit some native memory. [Narrow codes](metadata/NARROW.md) remain an isolated experiment. Adoption requires replacing the original storage and accounting for conversion and peak workspace. |
| 7. Share one grouping across two designs and a plain matrix | The local probes below cover values, ordering, alignment, allocation and repeated binding for a specific owned workload. |

### 7. Sharing one grouping

The [R](metadata/partition_check.R) and [Python](metadata/partition_check.py)
probes compare a treatment-coded interaction, full indicators and a plain
matrix with independently expanded columns. They specify first-occurrence
order plus an empty level through `levels`. The default sorts keys. They
check counts, sums, broadcast and bound scores, then reverse one selection
and require rejection. Unlabelled matrices rely on caller-supplied order.

The checks separate building a grouping from reusing it. A different
level order or empty-level policy can still require new codes at
construction. A general presentation map over one shared membership
remains open.

- **Simple sums must build no row lists.** Both probes check traced
  allocation against the size of one full integer row index. R includes
  kernel scratch obtained through `R_alloc`. Python checks the code buffers
  entering C. Its memory tracer cannot see all native allocations.
- **Rebinding the same owned inputs must avoid row equality scans.**
  [R](../../r/R/groups_public.R) compares source and view tokens and reuses
  the private membership handle. [Python](../../python/src/XtX/_groups.py)
  remembers the last checked sequence of private row orders. The probes guard
  against recoding and inspect these paths. A changed binding or live Python
  index can require fresh comparisons. R can still copy group labels.
