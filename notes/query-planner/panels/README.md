# Workspace and BLAS interruption experiments

Kata n4xq and s4k1. Keep both limits for now. Neither number is a mathematical optimum. Changing the underlying algorithm would be preferable to calibrating either one on this host.

## What the panel controls

* In [tiles.c](../../../c/src/tiles.c) the panel layout reserves space for matrix columns and live row vectors. A quadratic form also needs a product. The general row program counts the matrix, registers and predictor. Both can subtract a borrowed matrix from the allocation **after** calculating the block length. C-order input uses a transposed view with leading dimension p. F-order input keeps leading dimension n where representable by BLAS. See [pointer probe](../plain-probe/direct.csv). A Hessian uses writable scaled columns. Gram actions still require packed space.
* In [rows.c](../../../c/src/rows.c) dense row products also bound rows by the reduction block. Factor updates use a packed matrix. Selected products have a separate eligibility check because a single row may exceed the panel target. [Lifting it](selected.md) lost 40 of 41 affected single-response comparisons.
* In [contract.c](../../../c/src/contract.c) the repair panel depends on the larger of two packed widths. This has no borrowed matrix to subtract. The repair, chunk and BLAS constants have distinct responsibilities.

Trial 1 sizes borrowed panels by the remaining live width. The ordinary diagonal plus response can then process up to 65,536 rows at once, even at width 65,537. The per-worker panel stays at an 8-byte minimum. In the quadratic case at width 8, length goes from 3,640 to 6,553 and scratch from 291,200 to 524,240 bytes. The writable Hessian control stays at 5,957 rows and 524,216 bytes. These are actual buffer requests excluding private output accumulators. Changing the partition also changes summation order. Maximum absolute differences were 1.46e−11 for the panel and 7.4e−13 for the quadratic. Unchanged controls reproduce the reference. No bitwise equality claim is made between partitions.

## What the product tile controls

[structured.c](../../../c/src/structured.c) uses 512 twice. The area times 2,048 rows is an interrupt work estimate. Above the estimate it also cuts output blocks into tiles. Independent scalar moment work has a separate budget of 16,777,216. Both variants keep this scheduling and packing per input block. Trial 1 runs each independent packed rectangle or square in a full BLAS call where possible. No input is packed a second time. The symmetric unweighted case uses SYRK plus a possible rectangular tail. Weighted upper updates with two different panels now pay for the full rectangle, including the unused lower part. Splitting solely by output block cannot recover all that work. One wide BLAS call can delay the next interrupt.

## Measurements

Each cell sums per-case medians in milliseconds, current → trial, including one and four requested XtX workers. BLAS and OpenMP launch settings are in the headers. Requested and active workers can differ. Logs show a single active team member on short structured cases and three for the largest Python product. Peak RSS is sampled separately. The host was shared and the large R four-thread changes in particular need independent replication.

| Operation | Python 1 | Python 4 | R 1 | R 4 |
|---|---:|---:|---:|---:|
| Diagonal + response | 43 → 40 | 46 → 44 | 14 → 13 | 12 → 11 |
| Quadratic | 158 → 159 | 106 → 102 | 102 → 96 | 59 → 61 |
| Gram | 366 → 338 | 127 → 118 | 117 → 116 | 176 → 98 |
| Weighted Gram | 566 → 660 | 201 → 224 | | |
| Rectangular response | 695 → 652 | 366 → 350 | 201 → 196 | 337 → 120 |
| Mixed Gram | | | 147 → 134 | 269 → 180 |
| Many scalar interactions | | | 177 → 178 | 160 → 198 |

Python single-thread weighted updates inside tiled batches went from 48 calls to 10. The longest observed update between polls rose from 31 to 121 ms. For rectangular responses the corresponding figures were 60 to 14 calls and 34 to 95 ms. These durations measure uninterruptible BLAS work, excluding packing, rather than end-to-end signal delivery. Weighted peak incremental RSS stayed around 25 MiB at one and 60 MiB at four. Quadratic peak incremental RSS at one went from 2.22 to 3.88 MiB. Python symmetry checks passed, as did R symmetric Gram checks. Maximum structured absolute differences are below 7e−13. The evidence supports keeping bounded work between polls and a consistent dense partition, with no additional choice by shape or layout.

## Replay

From the repository root on Linux with CPUs 4–7 available. The temporary build uses 59d5eb00. Instrumentation changes are confined to that export. [CSV summaries](summarize.py) print the median trial/current ratio and two lists containing summed wall and CPU ms, largest incremental MiB, maximum error, tiled calls, maximum elapsed tile ms, largest panel bytes per worker and observed team sizes. Zero calls means the small-work path handled those products or the case used another kernel. The raw log format is defined in [instrument.py](instrument.py).

```sh
d=notes/query-planner/panels
root=$(mktemp -d)
bash "$d/build.sh" "$root"
bash "$d/run.sh" "$root"
for b in 1 4; do
  R_LIBS="$root/lib" OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=$b OMP_NUM_THREADS=$b taskset -c 8-11 Rscript "$d/scalar.R" "$root/rss.so" >"$root/scalar-$b.csv" 2>"$root/scalar-$b.log"
done
python3 "$d/summarize.py" "$root"
```
