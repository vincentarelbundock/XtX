# Interrupt granularity in structured C kernels

[Source](../../../../c/src/structured.c) · [Timings and allocations](timings.csv) · [Reproduction](run.sh)

All three constants limit uninterrupted work. None determines the allocation size of the packed operands, moment tables or filled output. Both hosts supply an interrupt hook. The Python extension also rate-limits actual signal checks to once per 50 ms. An opportunity to check interrupts and handling a signal are separate events.

## What changes

* **PRODUCT_TILE (512)**. The ordinary route processes a 2,048-row block in one BLAS call if its dense work fits 512² × 2,048 inner products of scalar pairs and scalar work also fits. Short blocks and narrow rectangles can exceed 512 columns. The split route packs once per block, then divides the output into tiles. For an unweighted Gram, diagonal tiles use SYRK and off-diagonal tiles use GEMM. Weighted Gram uses GEMM. Splitting lets it skip lower off-diagonal tiles, while a single weighted call computes the full square. A 1,024-column weighted Gram thus computes 75% of the full square with 512 and 62.5% with 256. Assembly needs only the upper triangle.
* **MOMENT_BUDGET (16,777,216)**. Scalar work above the limit splits a block into row ranges with the packed block retained. On the tested factor × numeric XᵀY, work per row is numeric width times RHS count. At 64 × 128 the whole block fits exactly. At 64 × 129 it splits. With 256 × 512 each range is 128 rows. Packing, initial clearing and final reduction or assembly can still produce long gaps.
* **FILL_ENTRIES (4,194,304)**. This gives 2,048 columns per block of 2,048 rows. Narrower outputs combine multiple row blocks per worker using ceiling division, so this is an approximate interval. Crossing a column boundary can repeat scans of indicator codes. The outer column loop applies even with no host hook. Removing all subdivision makes a large fill run from start to finish without a check.

## Experimental design

The [C harness](bench.c) calls the shared C entry points with a timed hook, BLAS restricted to one thread and one or two requested OpenMP workers. A single row block can use only one worker. The four builds change just the three constants. Dense tests have no scalar moment work, factor tests have no dense BLAS part, and fill tests use neither product budget. This isolates the relevant constant for each operation.

| Build | BLAS tile | Scalar updates | Fill entries |
|---|---:|---:|---:|
| current | 512 | 16,777,216 | 4,194,304 |
| short | 256 | 4,194,304 | 1,048,576 |
| shared | 512 | 8,388,608 | 8,388,608 |
| whole | 65,536 | 10³⁰ | 1,073,741,824 |

Whole disables subdivision for these examples while preserving the ordinary between-block checks. Shared tries the nominal reduction budget for both scalar operations and fill. G and W are unweighted and weighted Gram. X is numeric XᵀY. M is XᵀY with an eight-level indicator crossed with p numeric columns and k RHS columns. F fills a numeric matrix, I fills indicators, and J fills indicators in reversed column order. Inputs are deterministic binary fractions.

Each build runs twice in reverse order on the second pass, with one warmup and three timed calls per case per pass. The median covers all six calls. Gap is the median of the longest interval within each call, counting time from entry and up to return. Check frequency also depends on worker count and shape. Peak bytes tracks simultaneous requested core scratch, excluding inputs, output, BLAS internals, allocator overhead and stack. A warm output and malloc reuse can understate cold-start costs. This is one Ryzen AI 7 PRO 450, CPUs 8 and 9, GCC 15.2 with OpenBLAS 0.3.33. Other jobs used the host concurrently. The two visits and the unchanged BLAS tile in the shared build give useful noise controls.

## Results and decisions

Selected medians in ms. Each cell gives elapsed time / longest gap.

| Workload | Workers | Current | Short | Shared | Whole |
|---|---:|---:|---:|---:|---:|
| 4,096 × 1,024 Gram | 1 | 107.5 / 19.2 | 127.2 / 16.3 | 118.0 / 21.4 | 127.4 / 59.5 |
| Same weighted | 1 | 150.2 / 29.5 | 152.2 / 17.6 | 146.9 / 28.6 | 209.0 / 97.9 |
| Same weighted | 2 | 97.5 / 37.7 | 91.2 / 23.0 | 106.1 / 41.2 | 119.9 / 119.9 |
| M, 4,096 × 128, 256 RHS | 1 | 45.4 / 5.7 | 38.6 / 2.6 | 47.0 / 3.1 | 44.7 / 22.2 |
| M, 4,096 × 256, 512 RHS | 1 | 204.3 / 12.0 | 242.1 / 10.2 | 237.7 / 11.8 | 215.6 / 114.7 |
| I, 4,096 × 4,096 | 1 | 9.1 / 2.8 | 6.9 / 0.5 | 7.7 / 4.0 | 11.3 / 11.3 |
| I, 4,096 × 4,096 | 2 | 6.2 / 3.5 | 6.7 / 1.0 | 6.2 / 6.2 | 7.7 / 7.7 |

**Keep output tiling.** Deleting it increases work for weighted Gram and greatly enlarges callback gaps. A change from 512 to 513 columns increased checks from two to six on the one-worker unweighted case, with similar elapsed times. Smaller tiles often reduced gaps, but the effect on elapsed time varied. The measurements support splitting and leave the optimal tile size open.

**Keep sub-block scalar checks.** A single 2,048-row block can require hundreds of millions of updates. Shorter batches helped the 128 × 256 case and hurt 256 × 512. Merging scalar and fill policies at 8,388,608 units did not reliably improve responsiveness or time. These units have different costs.

**Keep bounded fill batches.** The time differences were small and sensitive to load. Even the whole version retained row blocks but offered no checks on any of the tested fills. Scaling width and height makes that gap unbounded. There is no evidence here that exactly 4,194,304 is best. The main reason to revisit this value would be a specified cancellation latency requirement.

The split path added just 48 bytes per worker on this platform (a packed product descriptor). On weighted Gram, current peak scratch was 50,673,544 bytes versus 50,673,496 whole for one worker. On the largest one-worker M case it was 29,368,608 versus 29,368,560. All tested fills used two bytes of heap scratch for one term, plus per-worker stack including a 2,048-double local array. The 4,096-square fill result alone requires 128 MiB. Smaller tiles cannot reduce that output footprint.

## Reproduction and checks

Run here with GCC, OpenMP, OpenBLAS, CBLAS headers and Python 3. Set CPPFLAGS and LDFLAGS for nonstandard install paths and adjust CPU IDs for the host.

```sh
out=$(mktemp -d)
taskset -c 8,9 sh run.sh ../../../../c "$out"
```

The script emits raw measurements and a [summary](summarize.py) in the scratch directory. The timing sweep used 816 calls after warmup. A separate validation build enabled extra reference checks outside the measured code. The supplied script includes both passes. All four builds agreed on whole-output checksums for all 34 configurations. Independent verification compared every fill entry and 257 sampled positions per product call against direct evaluation. All passed. Binary-fraction data avoid rounding differences for these dimensions. These checks do not measure floating-point drift for general inputs or interrupted execution. The timing hook measures opportunities to check, excluding the cost of an actual host signal handler.
