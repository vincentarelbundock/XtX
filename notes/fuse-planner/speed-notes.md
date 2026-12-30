# Where a `design_fuse()` block spends its time in memory

From `cancelling`, for the planner. Python, branch python-review at 883fac1e, one XtX thread, one BLAS thread, `~ x + z + f` (p = 10).
Counts are user instructions of the calling thread: the load of the machine does not change them. The times (CPU, minimum of 9)
were taken under load, so compare them within a table only. Scripts, in `$S/agents2/cancelling/bench`:
`fixed.py` (table 1), `fixed3.py` (table 2), `fixed4.py` (imports), `fixed2.py` (profile at 1e5 rows). Run one with
`PYTHONPATH=<tree>/python/src OPENBLAS_NUM_THREADS=1 $S/venv/bin/python fixed.py`. R was not measured.

## 1. Two different losses

| thousands of instructions | 100 rows | 1,000 rows | 1e5 rows |
|---|---|---|---|
| empty block | 68 | 68 | 68 |
| X'WX and X'Wy, block, vector `y` | 519 | 611 | 10,784 |
| the same, matrix `Y` with one column | 618 | 676 | 7,084 |
| the same, two separate calls | 136 | 193 | 6,267 |
| the C call that does both (`_core.gram(w, y)`) | 58 | 101 | 4,896 |
| logit Newton step: block / separate | 1,010 / 233 | 1,197 / 330 | 21,637 / 10,480 |
| `X b` and diag(X V X'): block / separate | 514 / 313 | 637 / 441 | 20,947 / 21,272 |

- **Up to about 1e4 rows it is a fixed cost**, 200 to 870 thousand instructions more than the separate calls (30 to 120 us here).
  It hardly depends on n. No kernel can win it back at 1,000 rows, where the separate calls take 193 thousand in all.
- **At 1e5 rows the fixed cost is about 4% of the block. The loss is the choice of kernel.** With a vector `y` the block
  takes the tile kernel, which needs 2.2 times the instructions of the augmented Gram, although there is no `X b` to share.
  Without a predictor the tiles have nothing to save.
- Instructions mislead for the Newton step: the block has twice as many but took 2.1 ms against 2.5 (it writes no vectors of n
  values and computes `exp` itself). Judge that case by time, on a quiet machine.

## 2. The fixed cost of X'WX and X'Wy at 100 rows (516 thousand, parts are inclusive)

| part | thousands | could a planner in C save it? |
|---|---|---|
| the tile kernel (`_core.tile_expr`) | 69 | no; the augmented Gram takes 44 to 58 |
| `fuse_tiles()` without the kernel: match the pattern, compile the expression, check the inputs | 167 | nearly all |
| `Scope._plan()`, called twice (the core's `graph_stages()` is 3 of the 48) | 48 | nearly all |
| `Scope.refs()`, a walk over the operands, 5 calls (part of `add()` and `compute()`) | 82 | most, if a node lists its operands once |
| the rest of `add()`: 4 nodes | about 60 | no: Python objects |
| enter, exit, results, an empty block | about 60 | little |
| `n_threads()`: reads `OMP_THREAD_LIMIT` at each call | 11 | yes, `omp_get_thread_limit()` in the core |

- The largest single part is Python code that recognises patterns and compiles row expressions (`_tile_plan.py`), then
  `_paired.py` for matrix `Y` (`normal_pairs()`: 106 without the kernel) and prediction pairs.
- 19 `from . import x` inside functions run in each block. Answering them from a dictionary saves 43 of 517 thousand
  instructions (8%). Moving them to the top of the modules needs no planner.

## 3. What a planner in C can reach

My estimate, not a measurement: without the three "nearly all / most" rows, 516 becomes 230 to 270 thousand at 100 rows. The two
separate calls take 136. **So a block of two products still loses below some 1,000 to 10,000 rows**, by about 15 us
and no longer 40 to 60. To be "never slower than separate calls", two rules matter more than the language of the planner:

1. **Tiles only with a predictor.** Otherwise the augmented Gram: at 1e5 rows 10,784 -> about 7,000 thousand. The test
   `test_products.py::test_graph_reuses_only_fresh_tiled_gram` fixes the present choice, so it is a decision for the maintainer
   (`$S/reports/speed-tiles.patch` shows the change).
2. **Do not plan what cannot pay.** The gain grows with n and the cost does not. With few rows, run the nodes as they are
   recorded. The limit should come from counts that the core has (rows, entries per row, nodes), not from a timing.

The rest of the loss for matrix `Y` at 1e5 rows (7,084 against 6,267) is work per row that the plan makes unnecessary: the product
`W[:, None] * Y` is still computed, though the kernel takes `W` and `Y`; and `safe_product()` scans `w` and `Y` (7.5 instructions per value each).

## 4. Terms that cancel (new in branch `cancelling`)

The row kernels now leave out by themselves the terms of `D1 - D0` that cancel. A planner need not know the rule. If it estimates the
work of a joint design, `xtx_rows_entries_mean()` counts the entries that are left.
