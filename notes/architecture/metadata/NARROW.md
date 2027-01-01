# Fresh grouping codes

This standalone probe asks whether a prepared local grouping should pack freshly
generated one-based codes once at binding. Existing groups can already share
their codes with a design. Packing a second copy in that case costs memory.

Run from the repository root on an idle machine, one process at a time.

```sh
ulimit -c 0
cc -std=c11 -O3 -march=native -fopenmp -ffp-contract=off -DXTX_NO_CONTRACTION \
  -Ic/include notes/architecture/metadata/narrow.c -lm -o .arch/narrow
OMP_NUM_THREADS=1 .arch/narrow 1
OMP_NUM_THREADS=4 .arch/narrow 4
```

The argument fixes the worker count. The probe uses the core arithmetic header
directly. No package, R, Python or BLAS runtime participates.

## Workload and checks

Five million rows have deterministic, shuffled positive group codes. At 64
groups compare int32, uint16 and uint8 on the same data. At 1,024 groups
compare int32 and uint16. Each operation computes one or three columns of
grouped weighted scores, with the same checked tile loop, direct membership
loads, worker-local compensated cells and ordered worker merge for every
width. A tile holds 1,024 rows. No call widens an array.

Weights and signed columns are small binary fractions. Each product is an
integer multiple of 1/32768 with magnitude at most two. Even five million
absolute products fit exactly in binary64 at that resolution. Compare every
result to the direct reference outside timing. Abort on failure of the shared
acceptance check. This isolates storage effects and does not exercise exact
replay. Separate checks exercise 255 and 65,535 groups, wider domains even
when unobserved, omitted zero versus forbidden zero, negative and oversized
codes, a smaller mismatched domain and an empty group.

## Reading the TSV

Packing is serial and includes allocation, validation and conversion from
an existing int32 vector. Input generation, reference checks and freeing the
source are excluded. Allocation can reuse pages. Scores include validation,
clearing preallocated worker scratch, accumulation, merging and checking the
result. After one warmup per variant, seven rounds rotate variant order.
Times are wall-clock medians. Paired gain is the median of within-round
int32 time minus candidate time. Break-even calls round packing time divided
by positive paired gain up to the next whole call. NA denotes the baseline
or no measured saving. Repeat before relying on a small gain.

Memory columns are calculated code payload bytes for deploying **one**
variant, excluding object headers and shared score buffers. The int32 baseline
retains 20 MB. Packing to one byte peaks at 25 MB while both buffers coexist
and retains 5 MB after the source dies. Two bytes peak at 30 MB and retain
10 MB. The probe deliberately keeps all variants for pairing. Its process
peak therefore differs from those deployment figures. The input columns and
weights add 160 MB, plus small outputs and worker scratch.

Adopt only if the original codes can be released, real binding retains the
predicted savings, and paired runs on target machines justify the upfront
cost for expected reuse. Also compare construction plus one score. Results
do not establish a benefit for shared design factors, table construction,
public code access or workloads that require repeated widening.
