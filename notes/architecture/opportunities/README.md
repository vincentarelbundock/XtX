# Ordinary products, factor interactions and SQL contrasts

These changes follow the [validation study](../verification/README.md). Its timings describe the earlier implementation. The checks here use small local examples.

## Shared operations

R and Python bind ordinary products to the existing [row views](../../../c/src/rows.c).
The [reducer](../../../c/src/reduce.c) handles scores, Grams and weighted squares,
including retries for nonfinite operands. Python packs requested columns before
converting dense inputs. A response batch that finishes before a later decline
keeps its result. Unweighted dense Grams share the checked tiled product with
rectangular inputs. The [arithmetic notes](../ARITHMETIC.md) cover error
bounds. The [deletion review](review/README.md) separates the
architectural changes from the performance experiments.

A [sufficient condition for QR](qr.md) uses the triangular factor already
computed by LAPACK. When it succeeds, the original full-rank, unshifted
factor can be returned without the sequential search.

## Independent axes

For a numeric slope x and two binary factors, use the same four column names
and order in either host. R uses one-based indices and Python uses zero-based
indices. The first factor varies fastest within these four columns.

```r
X <- design_blocks(list(list(
    names = c("aa", "ba", "ab", "bb"), values = list(x),
    factors = list(list(codes = f, positions = 1:2),
                   list(codes = g, positions = 1:2))
)), n = length(x))
```

```python
X = XtX.from_blocks([dict(
    names=["aa", "ba", "ab", "bb"], values=[x],
    factors=[dict(codes=f, positions=[0, 1]),
             dict(codes=g, positions=[0, 1])]
)], n=len(x))
```

Each axis accepts selected levels, an explicit map or a contrast table.
A map can send several levels to one column. An indicator interaction
computes its column from component strides inside the row panel. This
preserves empty combinations and does not infer a hierarchy from observed
rows. General contrasts retain the ordered row reader.

Remote selectors and predictions share the component descriptions used
for assembly. A mixed selector can use individual factor lookups. A
coefficient product can still need one value for each combined level
and response. The [Python reference](../metadata/reference.py) uses
the same treatment and sum formulas in memory and in DuckDB. R retains
a bounded grid fallback for terms without prototype metadata.

## Experiments outside the package

- [Grouped dense Grams](grouped-gram.md) reuse the checked tile routine
  after gathering each group. Packing costs and peak workspace remain open.
- [Independent weight vectors](lanes.c) compare simultaneous compensated
  sums with changing the reduction order inside a single dot. The former
  preserved accumulator state on the local example. The latter changed it.
  The experiment covers one column pair and excludes binding and replay.

There is no automatic occupancy planner, factor elimination or new
weight-count cutoff. Group diagnostics describe the bound observations.
