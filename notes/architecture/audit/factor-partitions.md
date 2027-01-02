# Factor partitions in the row executor

**Recommendation.** Give each mapped factor one decoder and give each mapped reduction one list of distinct moments and their destinations. Start inside `xtx_reduce_rows`. It already handles prepared products and ordinary weighted products in R and Python (`r/R/algebra.R:1620`, `python/src/XtX/_ops.py:52`). No new host API, data scan or model-specific kernel is needed. The counts below are derived from source at `1086f9fa`. A [separate experiment](NEXT.md#2-represent-repeated-factor-partitions-once) measures compact storage.

## What 4,032 counts

Take `~ x * f` with 64 treatment levels, a leading intercept and 128 columns. Write F for the 63 indicators and U for the corresponding slopes xF. With the paired path available, the first eligible treatment term includes the omitted level in place of the intercept when levels × width × workers ≤ rows. At 100,000 rows and four workers the test passes. See `c/src/tiles.c:917–946`.

`pair_size` recognizes the same term twice by address. F and U are different terms, so FᵀWU reserves **64 × 63 = 4,032** accumulator cells. Only 63 can receive a contribution, since a row cannot be in two levels of f. This is worker storage, not 4,032 multiplies per row. Without intercept partitioning the rectangle is 63 × 63 = 3,969.

| Gram storage per worker | Partitioned | Ordinary or wide retry |
|---|---:|---:|
| Current | 1 + 64 + 64 + 63 + 4,032 + 63 = 4,287 | 3 + 126 + 126 + 3,969 + 63 = 4,287 |
| Compact FᵀWU only | 318 | 381 |
| Reuse identical moments too | 192 | 192 |

For the partitioned case keep 64 sums of w, 64 sums of wx, 63 sums of wxx and **one global wxx**. For the retry keep three global moments and three per nonreference level. Never reconstruct a global row-order sum from group totals. Each cell costs two `long double` values. At 16 bytes each this saves 131,040 bytes per worker before metadata. The final dense Gram still needs 128² doubles. These counts assume shared inputs are identifiable and a single ungrouped mapped Gram.

## One representation, three steps

1. **Decode once per tile.** Intern a partition during layout by code buffer identity, row alignment, adjustment, number of levels, width and identical level-to-column mapping after `layout` has validated unit contrasts. Compare the actual map when addresses differ, never variable names, local factor IDs or level counts alone. Use the same normalized omitted marker for all negative map entries. Require the same proven treatment or identity mapping for compaction initially. Different, reordered, nonunit or many-to-one contrasts retain their current routes. Do not scan two length-n vectors to infer equality. Distinct copies may miss sharing safely.

   Store one checked index array per partition **per worker**. For the shared treatment case store ordinary indices −1 through 62. A full consumer adds one to include the omitted level, a reduced consumer skips −1, and predictions always use the ordinary index. Keep logical adjustment, invalid-code rejection and original model-column addition order. No per-binding mutable scratch. This replaces the repeated per-term decode at `tiles.c:1430–1454`.

2. **Represent each pair once.** Replace the matching nested walks in `column_cells` and `column_product` with one layout builder. Each entry describes the bucket addressing, numeric operands in multiplication order, accumulator kind, offset and scatter destinations. Independent partitions retain rectangular addressing. A shared partition needs only the intersection of active buckets. For FᵀWU, bucket j scatters to (j+1,j) in the full rectangle and (j,j) in the reduced one. The intercept margin for each slope is that same cell. Zero the public output first, then scatter, copy binary diagonals and mirror as today. A retry has a separate immutable layout. Reserve the larger of the two lengths, with a consistent correction offset. Do not assume compact lengths match.

3. **Alias identical moments within one result.** Use the same weight instruction, bucket and accepted rows, numeric buffer pointers in order, precision, range checks and accumulation order as the identity test. An exact unit multiplier can be dropped. FᵀWU reads the nonreference wx buckets of xᵀWF, and the U diagonal reads xᵀWU. On retry the intercept against U can read the same reduced wx buckets. Preserve all screens, including omitted rows in the full wx pass. A distinct weight root still needs its own reduction. Keep aliases local to one result so selection and an unrelated retry cannot change a successful result. In the example the partitioned Gram goes from six term-pair scans per tile to four, after one shared decode. It still evaluates the expression once per tile on the first pass.

## Numerical and resource boundaries

Keep `partition_intercept` eligibility, `packed_score` lane boundaries, product residuals, unit corrections and `merge_cells` order over unrounded buckets and workers. Do not substitute grouped sums for a global dot or reorder wxy. On a range failure replay that whole result on every worker in original row order. Keep successful outputs in their original layout. Do not share writable indices or mutate the caller's layout during replay.

Retain the old logical length in **both** work and scratch estimates for `xtx_reduce_threads` initially. Changing worker count changes chunk boundaries and potentially bits. Allocate only physical cells. Charge additional descriptor and index storage, check size arithmetic before allocation, and keep the streamed pair walk as fallback when a descriptor per pair would dominate scratch. The 256 MiB limit in `xtx_core.h:152–162` bounds extra workers only. Keep concurrent calls independent and allocate before entering OpenMP.

Retire duplicate factor decodes, separate size and scatter rules, and implicit self-pair tests for eligible mapped terms. Leave grouped, general, SQL and dense routes alone. The older `group_tile` and `expand` (`tiles.c:465–525`) use different double moments, callbacks and merge order. Retire them only after those clients use the same contracts. Do not route the row executor through them.

## Acceptance probes

- Check each binary against independent references at one and four workers. Require repeatability within a fixed configuration. Cover ordinary weighted and prepared Gram, score, prediction, rectangular products in both orders, selected outputs and simultaneous bindings. Check error outcomes, structural zeros, symmetry and exact residuals against independent references.
- Instrument decoder count, row visits, allocated cells, actual workers and replay flags. At the example size require one decode of shared f per tile, 192 cells when x is shared, four moment passes and no extra scan. Force nonpaired execution and exercise the partition boundary at 32,767 and 32,768 rows with four requested workers. Check empty and reference-only levels, permuted and unrelated maps, different codes with the same labels, logical factors and invalid codes.
- Extend `python/tests/test_prepared.py:990–1057` and R equivalents to `~ x * f`. Check the −2⁻⁵⁴ product residual, opposite terms across workers, the unit amid 10⁴⁰ and 10²⁰, and a retry triggered by x alone. Select a second safe result beside the failing result. Its bits must not change. Include concurrent calls with different coefficients and weights on one owned design.
