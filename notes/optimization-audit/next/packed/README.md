# Numeric selected products

The [selected Gram kernel](../../../../c/src/rows.c#L1888) now packs the requested columns in order. An unweighted symmetric request calls SYRK. Otherwise GEMM updates the rectangle with weights applied to the left. A weighted symmetric request packs and checks X once, keeping the original panel on the right and writing WX into the left panel. The [single-pack](once.csv) version improved on [double packing](twice.csv) in all eight weighted symmetric comparisons. These timings use the square subset of the main script.

## Scope and bounds

The packed layout requires ungrouped contiguous input rows and resolved numeric pointers. A null pointer supplies an intercept. Repeated and reversed columns are valid. The existing BLAS panel budget limits additional storage to 65,536 doubles (512 KiB) per worker across both operands. Panel height respects the existing interrupt budget. If even one row cannot fit, the ordinary loop can interrupt within that row. The caller restores BLAS thread settings before polling. The same worker chunks and two-level reduction remain in use.

A panel with exceptional values falls back to the ordered kernel before contributing anything. Previously completed panels remain in the sum. BLAS can change floating-point rounding and the result under cancellation. The [stress check](stress.R) verified 120 paired cases with repeats, missing values, infinities and extreme magnitudes. Exceptional result classes agreed and finite values passed a scaled tolerance of 1e−9. The package tests also exercise a late exceptional row and the partial last panel.

## Measuring the production change

[Workloads](selected.R) · [Earlier A](oldA.csv) · [Earlier B](oldB.csv) · [Final A](newA.csv) · [Final B](newB.csv) · [Scoring](score.py)

Each case calls the R entry to the C selected kernel with automatic duplicate search disabled. All areas qualify for the existing selected route. Cases cover 2,048–262,144 rows, integer and continuous designs, one and four requested workers, weighted and unweighted, both strip orientations, symmetric, single-column and repeated selections. Each build ran twice. The reported case time averages two medians of five calls. The original comparison ran old/new/new/old. After eliminating duplicate packing, both new runs were repeated against the saved old measurements. No workloads ran concurrently by design during these final comparisons.

| Requested workers | Faster cases | Earlier sum, ms | Final sum, ms |
|---|---:|---:|---:|
| 1 | 32/40 | 1,022.09 | 495.43 |
| 4 | 34/40 | 482.94 | 223.44 |

The new kernel won 58 of the 60 cases above 2,048 rows. The maximum absolute error divided elementwise by max(1, absolute dense reference) across all measurements was 1.62e−12 or less. With 65,536 rows, the unweighted 8 × 128 strip took 44.62 → 12.15 ms at one worker and 18.61 → 7.11 ms at four. The two larger losses were the weighted 16 × 16 square at 262,144 rows (20.47 → 26.64 ms, one worker) and an unweighted 64 × 64 integer square at 16,384 rows (9.29 → 13.39 ms, four). No extra crossover was fitted to these cases.

## Can we drop the 16× choice too?

The [old](old1.csv) and [initial packed](new1.csv) single-worker quick sweeps force each route. In 56 comparisons, always packing beat the prior area rule 51 times, but a full-width weighted case took 67 ms versus 60 ms for gathering in the same run. The [wider experiment](wide.R) at [one worker](wide1.csv), [four](wide4.csv) and [four repeated](repeat4.csv) showed noisy full-width costs, with a 1,023-column request still slower than full in both four-worker runs. The initial sweeps shared the host with other experiments. This evidence does not cover arbitrary widths, indexed rows or factor designs. Keep the existing host choice for now. In particular, always selecting could trigger scalar evaluation on very large products that cannot fit the interrupt budget for a single BLAS row.

## Reproduction

Run from this directory on Linux. Use absolute library paths from the [build notes](../README.md). Adjust affinity masks as needed. The final sweep uses the production code. The exploratory scripts predate the duplicate packing removal.

```sh
out=$(mktemp -d)
sh run.sh "$OLD" "$NEW" "$out"
python3 score.py "$out"
for lib in "$OLD" "$NEW"; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 R_LIBS="$lib" Rscript stress.R "$out/check.rds"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 R_LIBS="$NEW" QUICK=1 Rscript sweep.R "$out/raw.csv" "$out/quick.csv"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 R_LIBS="$NEW" Rscript wide.R
```
