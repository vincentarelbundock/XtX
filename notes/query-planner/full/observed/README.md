# Observed factor combinations in a full Gram

**Keep the existing default.** Two isolated C prototypes reduce scratch and assembly for very sparse combinations. Both hurt near-complete grids and tall inputs with perfectly correlated factors. The final p × p result is still required.

## Algorithms

The current plan keys each cell by its union of factor variables. It already shares a cell among several term pairs, with separate moments for distinct products. The prototypes keep that structure and change where each moment accumulates. For cells with more combinations than observations, compute one map from observations to compact IDs per union, keep the first observation per ID, and share that map across its moments. The main pass still accumulates in original row order. Assembly walks representatives and writes the active mapped entries directly to the cleared output.

* [Hash](observed.patch) reuses xtx_group_rows on the original integer code vectors. Storage scales with rows and observed combinations.
* [Direct](direct.patch) replaces the hash with an integer slot per possible combination, released before moment accumulation. This bounds the lifetime of the Cartesian scratch but still has to clear it.

Both experiments cover ordinary full Grams with ordered, injective index maps. Explicit contrasts, partial destinations, response blocks and cross-design products retain their existing algorithms. The worker count is fixed before compaction. Since accumulator length also controls when partial sums are flushed, the prototype backs out of compaction if the shorter buffer could trigger a flush. A better production design would separate logical reduction length from physical capacity. These are experimental patches only. Production would also require memory accounting across simultaneous row maps, overflow checks, interrupt support and host tests.

For 4,096 observations and two 1,024-level factors, 4,092 of 1,048,576 pairs occurred. A single pair moment falls from 8 MiB per worker to 32 KiB plus the shared lookup and first rows. This is a storage calculation, not peak process memory. The 2,047-column output still consumes almost 32 MiB.

## Results

Each entry is the median of nine warm Python D.crossprod calls in milliseconds with one worker, including result allocation. Each prototype has a separate control. All 24 output byte digests matched across both controls and both variants. Tests included one and four requested workers, a numeric control, a dense factor grid, overlapping interactions, mixed slopes, cancellation with signed extreme weights, a numeric NaN dropped at formula construction, and a NaN weight exercising ordinary fallback. This checks equivalence to the current implementation on sampled cases only.

| Design | Rows | Columns | Control | Hash | Control | Direct |
|---|---:|---:|---:|---:|---:|---:|
| Sparse independent | 4,096 | 2,047 | 3.62 | 1.67 | 3.33 | 2.25 |
| Identical factor codes | 4,096 | 1,023 | 0.62 | 0.26 | 0.47 | 0.32 |
| Same levels, more rows | 131,072 | 1,023 | 1.27 | 3.81 | 1.20 | 1.94 |
| All but one combination | 65,535 | 511 | 0.52 | 2.44 | 0.41 | 1.55 |
| Slopes | 8,192 | 1,022 | 2.06 | 0.92 | 1.77 | 2.74 |
| Shared factor interaction | 8,192 | 1,020 | 0.79 | 0.69 | 0.46 | 0.60 |
| Signed cancellation | 8,192 | 510 | 0.42 | 0.91 | 0.40 | 0.92 |

At four requested workers the 2,047-column case also improved, from 3.83 to 1.50 and 3.43 to 1.94 ms. Shared load made several other multiworker timings unreliable, including the unaffected dense numeric case. Block scheduling may use fewer workers. Avoid inferring global gains or a new cutoff. Most promising next step is consuming an existing validated map when a compatible factor partition is already available. That removes discovery overhead. Compare this with tracking touched slots while accumulating, which preserves direct lookup but still requires Cartesian scratch.

## Replay

Run `SOURCE=/absolute/path/to/python bash replay.sh` here with the package virtual environment on PATH. The source must match the pre-experiment Python package snapshot from /tmp/xtx-gram-base, with its synchronized core. The zero-context patches use that snapshot's line numbers. Adjust CPU affinity if needed. [Harness](measure.py), [comparison](compare.py), [baseline](base.csv), [hash results](new.csv), [second baseline](base-second.csv), [direct results](new-second.csv).
