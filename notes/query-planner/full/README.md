# Structured Gram scheduling and full Gram experiments

Kata wvrr and 9e1g under [3ftm](../epic-3ftm.md). All results compare in-memory working trees immediately before and after this round of changes. They exclude previous planner gains.

## What changed

The [planner](../../../c/src/plan.c) groups selectors and a live unweighted diagonal of the same factor design when no previous computation supplies them. Declining the selectors lets the ordinary Gram supply the diagonal on retry. An explicitly requested full matrix still takes priority. Both language bindings preserve their own indexing conventions. Python also recognizes the same Formulaic wrapper as the eager matrix product when lowering a default trace.

The [C kernel](../../../c/src/structured.c) now uses one iterator for sizing, assigning moments and assembling results. Full squares, separate designs and response rectangles use implicit bounds. Scattered entries identify the term pairs to visit. Diagonal-only terms need just squared columns. A requested off-diagonal inside one term promotes that term to its ordinary block. Selected numeric dots have separate destinations. Dense BLAS, standalone diagonal arithmetic, sparse execution and independent response squares remain available. This eliminates three separate descriptions of block order. It adds 159 net lines in the canonical C core including its header. Maintaining compact partial requests costs code.

For full Grams, workers now share immutable dense offsets. When there are no factor pairs the plan skips building moment maps and avoids unused worker scratch. Full Gram arithmetic, summation order and output size are unchanged. No fitted threshold or new public API was introduced.

## Measurements

The [final Python](scheduler/final/python.csv) and [final R](scheduler/final/r.csv) sweeps checked 320 configurations against dense references or expected errors. The [method and initial memory measurements](scheduler/README.md) describe eight shapes and one or four workers. Ratios below divide the sum of new per-case medians by the sum of baseline medians. A value below one is faster. This is an experimental mix of cases, not an estimate of any particular user's workload.

| Requests | Cases per host | Python ratio | R ratio |
|---|---:|---:|---:|
| Factor designs, pairs alone | 16 | 0.509 | 0.708 |
| Factor designs, diagonal with pairs or overlapping axes | 24 | 0.581 | 0.626 |
| Other selections, including dense controls | 30 | 1.086 | 0.931 |
| Full, diagonal, full intermediate or weighted controls | 56 | 0.991 | 1.008 |
| Invalid indices with diagonal | 14 | 0.957 | 0.977 |
| Tiny interaction, all requests | 20 | 0.893 | 1.138 |

The first two rows cover slopes, crossed interactions, a numeric and factor mixture, and eight factors. They improved in 38/40 Python and 37/40 R cases. On 30,003 rows and 249 factor columns with one worker, eight nearby entries plus the diagonal fell from 0.747 to 0.273 ms in Python and from 1.476 to 0.492 ms in R. Random pairs can touch nearly every term and save little.

Full Grams alone varied by run. The first final sweep gave ratios of 0.958 in Python and 1.054 in R. Repeating full, diagonal and invalid calls with 13 paired batches of four calls gave full Gram ratios of 0.994 and 0.980, and invalid ratios of 0.989 and 1.001 ([Python](scheduler/final-controls/python.csv), [R](scheduler/final-controls/r.csv)). There is no reliable full Gram speedup. Individual timings remain noisy. The R hybrid standalone diagonal rose 0.71 ms in that repeat. A [longer Python check](scheduler/final-check/python.csv) on dense, numeric and eight-factor inputs used 15 paired batches of five calls. Both eight-factor random regressions reversed. Dense and numeric selection totals were still 6% slower, with median ratios of 1.012 and 1.010 at one and four workers. The plans there did not change. The largest increase was 0.212 ms. Avoid adding a dispatch rule based on these differences.

## Full Gram alternatives

| Investigation | Decision |
|---|---|
| [Dependencies between factor counts](dependencies/README.md) | Deriving margins from existing joint counts is exact but revisiting wide tables can cost more than rereading rows. Try producing both during joint contraction. |
| [Storage and parallel reductions](storage/README.md) | Adopt shared offsets and skip empty maps. Further reductions from direct output and borrowed panels need cross-BLAS and lifetime checks. Preserve worker reduction order. |
| [Mixed designs](scheduler/README.md#mixed-designs-and-packing) | Direct pointers helped narrow selections but could hurt requests that read every column. Prune unreferenced columns before packing in a future trial. |
| [Sparse interactions](observed/README.md) | Neither hash nor direct maps won across sparse, correlated and nearly complete grids. Look for reusable partitions before building new ones. |
| [Integer and Boolean](types.md) | Bitsets are promising for already encoded binary blocks. Repacking all inputs penalizes narrow and multi-bit designs. |
| [Repeated rows](rows.md) | Even proven repeats can lose with four workers. Regrouping signed weights can change a finite answer by an entire unit. |

The [review](../litreview-followup.md) suggested working backwards from consumers, measuring live storage independently and sharing grouped aggregates. The strongest gains here came from omitting entire term pairs. Grouping by observed levels or deriving distinct margins introduces work of its own. The existing rectangular selection heuristic, sparse table limits, worker budgets and block lengths were not tuned or removed by this experiment.

## Replay

The timing scripts accept prepared builds. First undo the [subsequent packing changes](packing/README.md#reproduce) in the disposable tree. To reconstruct the earlier production sources, apply [baseline.patch](baseline.patch) with `git apply --unidiff-zero` **only in a disposable copy of this revision**, then run `make sync` there. This patch excludes tests and generated copies. Use that tree for storage and observed-cell experiments. Run the scheduler driver against both builds as described in its [instructions](scheduler/README.md#method-and-replay). The final sweep uses PAIRS=7 and BATCH=2. The controls use MODES="full diag invalid". The Python repeat uses DESIGNS="numeric factors dense" and MODES="near random diag_near diag_random weighted".
