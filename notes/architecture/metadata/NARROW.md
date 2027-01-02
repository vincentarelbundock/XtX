# Fresh grouping codes

**Keep 32-bit codes for now.** In this standalone experiment, packing
five million existing codes added 0.48–0.61 ms. Packing plus one use
cost an estimated 0.13–2.28 ms extra in all 12 comparisons. For repeated
scores, packed codes saved time in all six single-column comparisons
and lost time in all six three-column comparisons.

[The 20 measurements](results/codes.tsv) come from [the probe](narrow.c)
at revision `2c3c70cc`, run on 2027-01-01 with CPU affinity fixed and
one or four OpenMP workers. These timings describe the standalone loop.

## Packing plus one grouped score

Milliseconds below are **sums of separately measured medians**
(`pack_plus_score_ms`). No end-to-end binding time was recorded. All
cases start with the same int32 vector. The baseline needs no packing.

| Threads | Groups | Columns | int32 | uint16 | uint8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 1 | 9.430 | 9.950 | 9.811 |
| 1 | 64 | 3 | 26.693 | 28.666 | 27.553 |
| 1 | 1,024 | 1 | 9.777 | 9.909 | — |
| 1 | 1,024 | 3 | 26.873 | 29.153 | — |
| 4 | 64 | 1 | 2.796 | 3.319 | 3.258 |
| 4 | 64 | 3 | 6.926 | 7.633 | 7.426 |
| 4 | 1,024 | 1 | 2.581 | 3.048 | — |
| 4 | 1,024 | 3 | 7.165 | 7.974 | — |

Serial packing includes allocation, validation and conversion. Seven
timings per width and domain supply one packing median for both column
counts. Input generation and freeing the source are excluded. Each score
includes code validation, clearing preallocated scratch, accumulation,
worker merge and checking the result. After one warmup per variant, seven
rounds rotate score order.

`paired_gain_ms` is the median within-round saving against int32.
For positive savings, dividing packing time by the paired saving and
rounding up gives 2–59 calls to break even. `NA` marks the baseline or
no measured saving. The largest saving was 0.459 ms for uint16 with
1,024 groups, one column and one worker.

Two small differences changed sign since an earlier exploratory run.
For example, uint8 with 64 groups, three columns and four workers went
from a 0.069 ms saving to a 0.002 ms loss. That run lacked a recorded
build revision and preceded changes to the arithmetic header. The table uses
only the pinned rerun. Small gains need replication.

## Limits and memory

One-based codes allow uint8 through 255 groups and uint16 through 65,535.
Use the declared domain including empty levels. Zero is reserved for an
explicitly excluded row. Separate checks cover both limits, unobserved
larger domains, invalid codes and a mismatched domain.

The calculated payload drops from 20 MB to 5 or 10 MB only after the
original 32-bit buffer is released. Both buffers together need 25 or 30 MB.
These figures exclude headers, 160 MB of inputs and weights, and worker
scratch. The process keeps all variants for pairing, so its peak differs.
No call widens a packed array. Reconsider only if an actual binding can
release the source and retain the savings through public access and reuse.

## Reproduction

On an idle machine, run one process at a time from the repository root.
Choose a fixed set of available CPUs. The example uses four Linux CPU IDs.

```sh
ulimit -c 0
mkdir -p .arch
cc -std=c11 -O3 -march=native -fopenmp -ffp-contract=off -DXTX_NO_CONTRACTION \
  -Ic/include notes/architecture/metadata/narrow.c -lm -o .arch/narrow
for t in 1 4; do
  OMP_NUM_THREADS=$t OMP_THREAD_LIMIT=$t OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
    taskset -c 0,2,4,6 .arch/narrow "$t"
done
```

The probe uses the arithmetic header directly without R, Python or BLAS.
Each width uses the same shuffled memberships, 1,024-row tiles and
compensated cells. Products are multiples of 1/32768 with magnitude at
most two, so the independent reference sum is exact in binary64. The
probe checks every result outside timing and aborts if the arithmetic
check fails. This workload does not exercise exact replay.
