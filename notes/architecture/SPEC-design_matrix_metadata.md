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

[R](../../r/src/modelmatrix.c) stores the component references of each
term as offsets, slots and contrast selectors alongside its column counts.
[Python](../../python/src/XtX/_structure.py) stores ordered blocks with
slots and immutable encoding tables. The adapters resolve slots to live
buffers for C. Raw addresses belong only to a live binding.

## One interaction, four blocks

Take a measurement `x` and a factor `f` with levels A, B and C. Use
A as the reference. The encoding gives A the pair (0, 0), B the pair
(1, 0) and C the pair (0, 1). These blocks describe `~ x * f` in R
or a design built with [Python’s `from_blocks()`](../../python/src/XtX/_blocks.py).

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
also reuse a sum within one product when the encoding, selected rows,
weights, ordered numerical operands and accumulation agree. The optional
lookup table must fit within the storage saved by compact diagonals.
General contrasts can activate several columns at once and require a
more general product.

For [QR](../../c/src/chol.c), write `Cⱼ` for column j. Replacing `x`
by `x − a` changes just three columns, to `C₂ − aC₁`, `C₅ − aC₃`
and `C₆ − aC₄`. This gives a triangular change of basis.
A sample may suggest the shift. Local and remote structured QR require
the column identities to hold over **every legal level**, including
absent levels. If the core cannot establish the transformation, it
declines the shift.

## Three separate questions about rows

1. **Are the observations aligned?** Local inputs must describe the same
   rows in the same order. Callers supply that guarantee for positional
   inputs. Grouped bindings reject conflicting selections of one source.
   Python also checks comparable row indexes. DuckDB requires compatible
   source relations and filters on the same connection.
2. **Is membership shared?** A [partition](../../c/include/xtx_core.h)
   assigns one code per row. During a call C requires the same pinned
   code buffer, length, code origin, domain and exclusion rule. A gather
   creates a new buffer. Separate vectors with identical names, levels or
   counts supply no proof of shared membership.
3. **Do the codes produce the same columns?** Encodings can differ on
   one partition. Sharing a decoder permits separate maps. Sharing the
   diagonal layout additionally requires identical one-hot maps across
   the entire domain.

A grouping acts like an indicator matrix G. Gᵀx sums within groups,
Gv broadcasts group values and GᵀH counts intersections. One local
`design_groups()` object can supply `by` for several aligned designs
and a plain matrix. The grouping fixes the order of returned keys and
values, including any retained empty levels. A valid reference level still
belongs to a group. Missing keys are invalid for grouped sums. A
selected group batch can explicitly exclude rows using code zero.

## Ownership and reuse

- **Borrowed buffers** can change between calls. Validate them on use
  and keep them stable during the call. A read-only view alone cannot
  rule out a writable alias.
- **Owned buffers** have private immutable values. Reuse their checks
  for the same buffer. An adjacent borrowed column prevents caching a
  whole-design conclusion but leaves private column checks usable.

[R storage](../../r/R/storage.R) protects model-frame columns and the
layout behind separate handles. Matrix predictors may remain borrowed.
[Python storage](../../python/src/XtX/_storage.py) shares immutable bytes
and gives exported views their own array descriptors. Local bindings,
QR and operators capture borrowed values they retain. `design_own()`
lets multiple bindings reuse that snapshot. A DuckDB binding references
a live source. Keep the source stable and its connection open.

| Change | Rule |
| --- | --- |
| Replace a column | Retain a compatible schema. Recheck changed buffers and rebuild dependent summaries. |
| Reorder or repeat rows | Carry the selection through all operands. Rebuild membership and row-dependent facts. |
| Change contrasts | Recheck the encoding, support and QR transformation even if column counts agree. |
| Restore a saved design | Reestablish ownership and validation before trusting cached numerical facts. |
| Select fewer outputs | Follow only the required expressions. Preserve arithmetic for each requested result. |

## What to compute on demand

Build structural references at construction. Collect code ranges,
finiteness and magnitude bounds when validating buffers. R converts integer
predictors on first use and can retain conversions for owned columns.
Simple group sums need no row lists. Build product layouts for requested
operations and compute factorizations explicitly.

Keep the general row representation when support is uncertain. A local
prepared binding still requires a supported layout and numerical range.
Skipping structural zeros must preserve the host's missing and infinite
value semantics. The [local arithmetic contract](ARITHMETIC.md) defines
the common target for local reductions and its limits. SQL and QR have
separate arithmetic.

## Reusing a layout

For a prepared, ungrouped pair of mapped designs, the reducer can retain
one compact layout for that ordered pair of input slots. It creates the
entry when a product first qualifies. A score alone needs no such entry.
The optional information is a list of accumulator offsets and the facts
needed to interpret it. It holds no rows, labels, weights, results or
addresses of data.

On every binding, the live columns establish which encodings and numeric
buffers are shared. The reducer numbers those equivalence classes in
column order. It compares the full sequence of local numbers, widths,
intercept presence and reference-level choices before using the offsets.
The row count and thread budget can affect the reference-level choice.
They also affect how much working memory each worker can use. The usual
capacity checks still apply on a hit. A different shape, insufficient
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

This is a source assessment. None of the new reference cases or
performance studies has been run on this revision.

| Acceptance criterion | Where the implementation stands |
| --- | --- |
| 1. Construct, project, weight and explain the QR shift from blocks | The example above works as a description. Python accepts direct blocks. R has formula and matrix adapters. A general direct R block constructor remains open. |
| 2. Agreement with independently expanded columns | [R](../../r/inst/tinytest/test_metadata_contract.R) and [Python](../../python/tests/test_metadata_contract.py) contain independent reference cases. Cross-backend checks for labels, contrasts, absent levels and reordered rows still need to run. |
| 3. Same operation, same decision | The common local reducer chooses execution for supported inputs. Some dense host operations, general contrasts, sparse conversions and database operations have separate adapters. Equivalent inputs are not yet proved to take the same route everywhere. |
| 4. Membership and encoding identity | The C partition and map checks are separate. The compact layout requires proven identical one-hot support. Verify this with adversarial memberships and absent levels. |
| 5. Safe rebinding | Compatible prepared operations can reuse offsets. Python can retain a native term description. R retains the sparse schema and reconstructs native term views on each call. Validation records cover finiteness, magnitudes and code ranges, without every proposed signed extremum or constant fact. |
| 6. One-shot cost, repeated use and memory | Open. Measure construction, retained bytes and peak allocations before introducing narrower codes. Membership still typically costs four bytes per row, or 20 MB for five million rows. |
| 7. Reuse one grouping across aligned operands | Both bindings accept local groups and reject known incompatible views. [R](../../r/inst/tinytest/test_group_reuse.R) and [Python](../../python/tests/test_group_reuse.py) spell out cases for reuse and restoration. Simple sums can use codes directly. Mutable labels still require comparison. Proving zero repeated scans in the eligible cases requires instrumentation. |

The first three stages have working representations in the source.
Stage four covers the compact layout above. It does not cache every
term transformation. Some operations, including R column binding,
can still turn an encoded block into a dense one. Stage five remains
measurement-dependent. Keep the implicit intercept and sparse term
references, and measure before changing the physical format further.
