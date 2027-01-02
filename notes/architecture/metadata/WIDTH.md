# Wide matrix products

**Narrowing the input removed most of the cost of predicting from six
selected columns.** For all 512 columns and eight responses, tiling
reduced numerical retries. Parallel tiles then roughly halved the
four-thread time again. The last comparison had no main control.

## Paired timings

Each arrow compares two process medians in milliseconds within one
round. The last column gives the change in process peak MiB through
that operation, in the same round order.

| Series | Operation | Language | Threads | Round 1 | Round 2 | Peak change |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Baseline | Selected scores | R | 1 | 115.154 → 4.156 | 115.367 → 4.086 | +0.02, −0.41 |
| Baseline | Selected scores | Python | 1 | 105.778 → 4.033 | 105.530 → 3.877 | +0.19, +0.25 |
| Baseline | Selected Gram | R | 1 | 0.992 → 1.661 | 1.012 → 1.657 | +0.02, −0.41 |
| Baseline | Selected Gram | Python | 1 | 1.151 → 1.355 | 1.158 → 1.311 | +0.15, +0.20 |
| Projection and tiling | Selected prediction | R | 1 | 56.458 → 0.505 | 55.740 → 0.503 | −63.51, −63.61 |
| Projection and tiling | Selected prediction | Python | 1 | 8.530 → 0.497 | 9.187 → 0.494 | −0.80, −0.70 |
| Projection and tiling | Full scores | R | 4 | 30.857 → 10.002 | 30.890 → 9.929 | +0.41, +0.63 |
| Projection and tiling | Full scores | Python | 4 | 23.967 → 9.603 | 23.914 → 9.607 | −1.14, −1.29 |
| Parallel tiles | Full scores | R | 4 | 10.028 → 4.425 | 10.012 → 5.173 | +0.98, +1.56 |
| Parallel tiles | Full scores | Python | 4 | 9.516 → 4.860 | 9.999 → 4.931 | +0.76, +0.81 |

- **Baseline** (`width`) compares `meta0` (`3d540ce7`) with `designG`
  (`0c6a32c8`). The selected Gram lost ground against the starting
  architecture but still beat its paired main in both languages.
- **Projection and tiling** (`widthafter`) compares `designG` with
  `designH` (`6119ca2d`). Selected predictions use each occurrence's
  coefficient directly. On this fixture they took longer at four threads
  than at one. Four-thread full scores still took 2.03–2.04 times main
  in R and 3.92–3.95 times main in Python.
- **Parallel tiles** (`widthpar`) compares `designH` with `rectProbe`,
  an archive of `6119ca2d` with the [rectangular reducer](../../../c/src/reduce.c)
  later committed in `d5c8be30`. Production sources matched that commit.
  One-thread full scores had no consistent gain.

In separate one-thread [diagnostic builds](probe.py) at `fb426043` and
`6119ca2d`, full-score repair candidates fell from 3,062 to 57 of
4,096 cells in both languages. Neither needed exact replay. Fresh
partial products bound the [rounding depth](../ARITHMETIC.md) of each
tile. The parallel version merges worker sums in order.

## Scope

[All 256 records](results/width.tsv) retain two rounds per series.
Time ratios divide a build's median by its control's median within
series, round, host, threads and operation. Below one is faster.
`delta_peak_kib` subtracts the same control's peak. Main (`4f94fb5e`)
ran separately in the first two series. The last has `NA` for
`relative_to_main`. Do not chain ratios across series.

The [R](width.R) and [Python](width.py) probes start with a ready
20,000 × 512 matrix. `rhs8` computes XᵀY for eight responses. Each
selected call includes taking six columns in nonmonotone order with
one repeat, then computing a signed weighted Gram, XᵀY or Xb.
A warmup checks exact agreement with dense binary-fraction references.
Each process times seven calls per operation in that order. See the
[protocol](PROFILING.md#wide-matrices).

Linux `VmHWM` includes runtime, input construction, references, warmup
and previous operations. It cannot isolate allocations for one call.
A flat peak can hide new workspace. Compare within a language and
treat small timing and peak differences cautiously.
