# Grouping diagnostics

`probe.py` instruments the reducer before the block kernels. It does not
apply to later revisions, which keep no cache of row layouts.

## Checking the grouped result

Use the [local arithmetic contract](../ARITHMETIC.md#grouped-sums-and-means)
for sums, means and indicator products. In a single group, `2^60, 1, -2^60`
must give sum 1 and mean `1/3`. Use these known values as the reference.
Adding the three doubles in input order can lose the unit. Repeat with
selected and repeated columns, a second group and a retained empty level.
Check labels, group order and membership independently of the numbers.
At fixed settings, repeat the call and vary the other requested outputs
to check that common finite results keep their bits.

To isolate multiplication rounding, take `d = 2^-27` and two entries
`1 + d` and `−1` with explicit row scales `1 − d` and `1`. The first
product rounds to 1, so the grouped sum of these scaled entries is 0.
A residual of `−2^-54` would reveal that the reduction crossed the
rounding boundary. Separately check that a missing or infinite value
in one group leaves the other groups' finite results intact.

## Recorded layouts

[layouts.tsv](results/layouts.tsv) contains all 56 calls at `fb426043` and
the eight mixed-contrast calls at `0695f1a0`. Each used the mapped reducer
and matched its independent dense reference exactly on small signed integer
inputs. These historical counts describe layout and decoding. The small
integers cannot distinguish summation methods. All 4,096 rows were loaded
and decoded once, with no retries.
R and Python produced identical counters. For treatment and sum contrasts,
direct blocks and formulas used the same cells and passes. The prepared
treatment formula reused a layout, saving 72 scratch bytes.

| Operation | Cells per worker | Peak scratch bytes, 4 threads requested |
|---|---:|---:|
| Mixed Gram before → after | 4,353 → 257 | 220,292 → 23,772 |
| 64 levels, score + Gram, shared `g` | 256 + 640 | 47,936 |
| 64 levels, score + Gram, shuffled `h` | 8,192 + 12,288 | 987,968 |
| 256 levels, score, shared `g` | 1,024 | 101,840 |
| 256 levels, score, shuffled `h` | 131,072 | 12,586,448 |

The mixed design uses treatment contrasts for `f` and sum contrasts for
`x:f`. Both terms read the same level on each row. Aligning their levels
in `91cfbe44` removed a 63 × 64 rectangle and allowed reuse of another
64 sums. This leaves three scalar sums, two sets of 63 and two sets of 64.

Grouping by the original membership `g` fixes the active level within
each group. Shuffling into `h` preserves group sizes but requires separate
level totals and 4,096 additional code checks. Both return the same shapes.

`requested_threads` is the setting. `worker_slots` counts allocated slots,
two at 64 levels and four at 256 when requesting four, otherwise one.
Peak scratch covers the reducer across all slots, excluding outputs and
retained layouts. See the counter definitions below.

## Worker participation

[thread_check.R](thread_check.R) compared grouped sums and indicator
products with an independent reference at one, two and four threads
on 40,000 rows with 17 groups. At `2c1d2930`, [all 18 calls](results/teams.tsv)
used every requested worker. The mapped design required 1,088 accumulators
per worker and its column selection used 544. The dense example split
by whole columns and reused 17 accumulators per worker. Each call checked
the grouping codes 40,000 times in total. These observations describe
the work performed. Faster implementations can make different choices.

## Checking shared group codes

[The prepared example](group_validation.R) computes Xᵀu, Xᵀw and
Xᵀ(u + w) with 40,000 rows, eight columns and 17 groups. At one and
four threads, requesting all three answers used to check 120,000
codes. After the [change](results/group-validation.tsv) it checks
40,000. Two scores went from 80,000 checks to 40,000. A single score
still checks 40,000. A second call with fresh inputs repeated the
checks. Nothing about a borrowed buffer is trusted across calls.

The two direct scores still read 640,000 design entries. The computed
response still needs a row pass. The counters establish reduced work
in validation only. Every answer matched the exact integer reference
and the common outputs stayed unchanged as we added more scores.

## Reproducing the counts

Use a fresh archive under `.arch/study` and run [probe.py](probe.py) **before**
`make sync` and both package builds there. The script instruments the disposable
core only. Use this build for counts, never for timings. From the repository root,
set `build` to the archive and `py` to the Python interpreter with its new XtX
extension and dependencies. The R example assumes installation in `$build/lib`.

```sh
ulimit -c 0
set -eu
here=notes/architecture/metadata
python3 "$here/probe.py" "$build"
make -C "$build" sync
# Build and install both packages from the instrumented archive.
out=$(mktemp -d "$build/layout.XXXXXX")
for t in 1 4; do
    export XTX_THREADS=$t OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t
    R_LIBS="$build/lib" Rscript --vanilla "$here/group_validation.R"
    XTX_PROBE_LAYOUT="$out/r$t" R_LIBS="$build/lib" \
        Rscript --vanilla "$here/support.R" 2>"$out/r$t.routes"
    XTX_PROBE_LAYOUT="$out/py$t" "$py" "$here/support.py" 2>"$out/py$t.routes"
done
OMP_THREAD_LIMIT=4 R_LIBS="$build/lib" Rscript --vanilla "$here/thread_check.R"
```

Each successful [R](support.R) or [Python](support.py) check prints its dense
comparison on stdout. Match stderr labels to the records in call order.
Each `route:cells` pair gives the strategy and the per-worker cell count
for one result. Route 3 is mapped, 4 general, 5 striped and 6 split by column. The last
three fields count repair candidates, exact cells and exact terms.
`XTX_PROBE_TEAMS` can independently name a file for worker observations.

## Reading the layout file

A nonempty `XTX_PROBE_LAYOUT` appends one line per `xtx_reduce_rows` call.
Run one check at a time. Counts apply to this reducer only. Formula
construction, key coding and operations routed elsewhere are outside it.

- `n` and `G` give rows and groups. `ordinary=0` identifies a prepared call.
  `status=1` means success. `workers` counts allocated worker slots and
  `block` gives tile capacity in rows.
- `partitions` counts distinct mapped memberships and `maps` counts their
  distinct decoding tables. `shared` counts memberships identical to `by`.
  `rows` counts rows entering tile loads, including replays. `decoded`
  counts rows decoded per active partition. `checked` counts additional
  grouping range checks when the partition decoder cannot supply them.
- `setup` counts live scratch bytes after routing, including the first
  worker's column descriptors. `panels` counts additional worker storage
  and decoding buffers across the team. The largest simultaneous worker
  accumulator allocation is `workers * dots * dot_bytes` bytes.
- `strip` counts the largest extra strip allocation including gathered
  rows, index and retry buffers. `exact` counts the largest single strip
  of exact cells. `peak` measures simultaneous scratch bytes using arena
  requests and releases plus temporary layout-key storage. These fields
  overlap. Excluded are output arrays, stack, allocator overhead, BLAS
  workspace and retained cache entries. `cache` gives the retained layout
  bytes separately and `hits` counts reused layouts.

For `~ x * f` the indicator and interaction share a partition. Without
replay expect `decoded=rows=n`, even with distinct contrast maps. With
`by=g`, look for `shared=1` and `checked=0`. The shuffled `by=h` has the same
group sizes but requires independent checking. Compare the accumulator
counts and peak bytes while keeping the dense result dimensions fixed.
