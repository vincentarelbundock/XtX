# When a second accumulator pays

**Keep two-level summation. Leave 128 provisional.** The shared decision changes accuracy and scratch space even when the measured runtime barely changes. This study extends the [earlier group and crosstab tests](../../thresholds/summation/README.md) to the selected Gram and structured grouped-sum kernels, including the new direct rectangular loop. All changes were confined to a temporary build.

## What the constant means

In [rows.c](../../../../c/src/rows.c#L249), each worker has R input rows, C doubles in its accumulator and an estimate W of work per row. The merge interval is 128 C / max(1, W) rows rounded up to a whole block of 2,048 with a minimum of one block. A worker with more rows than this interval gets an extra C doubles. It periodically adds all of its partial sums into that second table and clears the first one. The last partial sum is folded in at the end.

* [Selected Gram](../../../../c/src/rows.c#L1136) uses W = 32 independently of the selection, including when the worker selector has its own operation estimate. For a dense rectangle a × b over G groups, the unrounded interval is 4abG rows. A balanced input then makes about 4ab additions per cell per interval. Increasing the width of an unrelated part of the result can change rounding in the first column. Replacing the fixed 32 in the scheduler and in this function simultaneously would confound those effects.
* [Structured grouped sums](../../../../c/src/gsum.c#L127) use W = 1 + sum of numeric product widths, factor counts and numeric component counts for a single grouping. For p separate scalar columns, W = 1 + 2p and C = (1 + p)G. A factor increases C with its level count even when each row updates just one level. This can also delay merges in the weight sum.
* Neither estimate knows group frequencies. A heavily used cell can receive almost all row updates while the mean occupancy remains small. The extra tables are separate from the per-worker outputs budgeted by [xtx_reduce_threads](../../../../c/include/xtx_core.h#L145).

## Results

The time column sums one median for each of 36 timed shape and worker pairs. The next two columns count pairs using at least one extra table and report the largest sum of those tables in a single call across all 38 pairs. Error columns are maxima across the same 38 pairs, scaled by the sum of input magnitudes and binary64 epsilon. The final column gives the worst **absolute** error in a deliberately ill-conditioned sum of weights.

| Policy | Time (ms) | Extra tables used | Peak extra MiB | Decimal | Positive | Signed | Cancellation error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current 128 | 399.28 | 18/38 | 0.531 | 38,362 | 100.95 | 1.72 | 464,872 |
| 16 | 397.63 | 36/38 | 1.125 | 3,166 | 8.80 | 1.69 | 61,776 |
| Off | 390.44 | 0/38 | 0 | 69,391 | 137.90 | 4.49 | 1,048,574 |
| Every block | 552.93 | 38/38 | 9 | 180 | 5.85 | 1.69 | 2,046 |
| Square root of R C / W | 418.61 | 38/38 | 9 | 2,418 | 5.87 | 1.69 | 43,668 |
| Square root of R G | 417.39 | 38/38 | 9 | 2,798 | 5.87 | 1.69 | 58,136 |

All finite intervals use the same block rounding. The first square-root method tries to balance the estimated number of updates per partial sum against the number of partial sums. The second uses the number of groups, eliminating both width and the work estimate for a dense per-group update. It remains an approximation for sparse factor columns.

### Counterexamples to simple rules

* **Remove the second level.** For one worker and a 4 × 4 Gram over 1,048,576 rows with a constant first column, the test puts unit weights between 2⁵⁴ and −2⁵⁴. Removing merges returns zero for a true sum of 1,048,574. All other policies miss 2,046 because all hit the same one-block floor. Moving the large pair to the end of each group reverses some results. Worst residual errors across the grid are then 2 without merges and 4 with each merging policy.
* **Always merge every block.** With 524,288 rows, eight scalar terms and 65,536 balanced groups, each group receives eight rows. The two-worker run adds 9 MiB of extra tables, taking measured core scratch from 4.53 to 13.53 MiB. The sampled positive sums were already exact. Every-block timing was 89.45 ms against 11.70 ms at 128. The same design with one worker went from 17.00 to 50.99 ms. Both square-root methods also allocated the extra space.
* **Trust average occupancy.** For eight scalar terms with 8,192 groups, 524,288 rows and one worker, 128 sets an interval of 557,056. It performs no merges. Under skew, lowering the target to 16 spends 576 KiB for a table, reducing the worst positive error from 100.95 to 2.71 scaled units. The first square-root method reduces it to 0.32. Under extreme cancellation these alternatives still miss 61,776 and 43,668 units respectively in the worst group.
* **Trust the last partial chunk.** A single-worker 8 × 8 selected Gram with 1,024 groups uses 744 bytes of kernel scratch at 262,144 rows and 525,056 bytes at 262,145 rows. That second table buys a final partial sum of one row. For this shape the measured errors at the larger size match the off policy on positive inputs. This is a weak reason to add another boundary check. Changing the layout or arithmetic can change rounding.

16 is the strongest small change for the measured accuracy trade-off. It is another arbitrary target and doubles the number of cases allocating extra scratch here. Neither square-root method justifies a global switch on this evidence. Keep the scheduler's work estimates separate from the numerical merge decision. If tighter accuracy becomes a requirement, specify an error objective and peak scratch budget first. A global change would also need tests of structured moments, diagonal products and tile derivatives.

## Reproduction and limits

From the repository root on Linux with GCC and Python 3, run

```sh
taskset -c 6,7 python3 notes/optimization-audit/followup/sums/run.py
python3 notes/optimization-audit/followup/sums/summary.py
```

[run.py](run.py) instruments only the interval selection in a temporary copy of rows.c. The six policies share one compiled loop. [study.c](study.c) calls the actual C entry points and records [1,140 observations](results.csv). [summary.py](summary.py) checks policy coverage and worker counts before aggregation. This run used GCC 15.2, -O3, OpenMP and disabled FP contraction on a Ryzen AI 7 PRO 450. The selected Gram uses explicit selectors on both sides. The first numeric column is one. Other columns are random signed powers of two from ½ through 2. Structured results contain the weight sum, scalar numeric sums and, in the factor cases, one additional categorical term. For Gram, a and b denote the two selected widths. For grouped sums, a is the numeric width and b is the factor level count when a factor is present.

Each of 19 shapes or orderings ran on one and two workers. Balanced codes are shuffled cycles, clustered codes are contiguous runs, and skew assigns about 90% of rows after the first cycle to group one before shuffling. Each group has three probes, including its weight sum, compared with independent binary128 sums of exactly representable products. The other probes cover the last output and one intermediate numeric column. The generated exponents and row counts fit the 113-bit reference precision. Decimal repeats the binary64 value of 0.1, positive uses 32 random fraction bits with exponents from −8 through 8, signed uses centered dyadic inputs, and the two cancellation cases place the large pair at opposite ends or together at the end. Singleton groups receive unit weight for cancellation. The probes do not test every output or nonfinite values.

Timings use positive weights, one warmup and seven measured calls in rotating order. They include output clearing, temporary allocation and release, excluding design preparation, validation against the reference and host dispatch. Scratch counts live bytes requested through the harness allocator above prepared inputs and output buffers. It excludes allocator metadata, stack and OpenMP runtime costs. The CSV retains timings for the last factor shape at 1,048,576 rows, excluded from timing aggregates due to possible overlap with another test. Other cores shared memory bandwidth. Even two policies executing the same no-merge path took 11.70 and 17.89 ms in the large two-worker balanced case. Small timing differences and isolated ratios are unreliable.
