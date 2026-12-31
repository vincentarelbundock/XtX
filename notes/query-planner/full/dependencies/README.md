# Can a required joint table supply its margins?

**Keep direct counts for now.** Two factors with a full unweighted Gram already require counts for their joint levels. The same counts determine the individual frequencies. Summing over a table of size a × b avoids two more passes over n codes but adds up to two traversals of a × b cells. This probes reuse across distinct moment keys, beyond the identical keys already interned in the C planner. See the grouped aggregates in the [literature synthesis](../../litreview-followup.md).

The [isolated patch generator](prototype.py) picks the smallest existing two-factor count table containing each single factor by variable identity. It removes the individual updates from the row loop and reconstructs those counts after combining workers, before applying contrasts. The table must use the same observations and level mapping. Counts are exact for these row counts. Numeric products and weighted sums retain their original order. For example, the weights 1e16, -1e16, 1 sum to 1 in order, but grouping rows 1 and 3 before row 2 gives 0. The prototype searches the planned moments linearly for each eligible source, retains all accumulators and makes no effort to change the number of workers.

[First run](first.csv) and [repeat](results.csv) each checked 40 R structured kernel cases against the same binary with the transformation disabled. The Gram matrices were identical in every case. The [driver](compare.R) uses two or five factors, indicator contrasts, optional continuous x, no deduplication, one or four workers, and nine randomized pairs of batches. The table shows median paired time ratios (derived / direct) across configurations in the repeat.

| Rows | Levels per factor | One worker | Four workers |
|---:|---:|---:|---:|
| 4,096 | 8 | 0.88 | 0.89 |
| 4,096 | 64 | 1.13 | 1.09 |
| 4,096 | 384 | 1.16 | 1.54 |
| 250,000 | 8 | 0.78 | 0.91 |
| 250,000 | 64 | 0.83 | 0.88 |
| 250,000 | 384 | 1.31 | 1.17 |

Concurrent builds affected individual timings. Both runs penalized the 384-level designs even at 250,000 rows where 384² < n. Simply comparing cell and row counts would make the wrong decision. The follow-up worth testing is to accumulate both margins during the existing joint contraction, which would remove both extra table reads. This requires care with omitted reference levels and shared tables read through several contrast maps.

To repeat, copy the synchronized R package to a temporary directory, run the generator once against the copy, install into an isolated library, and run the driver here. Results were collected before the final interrupt and empty-table changes in the scheduler.

```sh
work=$(mktemp -d)
cp -R ../../../../r "$work/r"
mkdir "$work/lib"
python3 prototype.py "$work/r/src/core/structured.c"
R CMD INSTALL --preclean -l "$work/lib" "$work/r"
R_LIBS="$work/lib" OPENBLAS_NUM_THREADS=1 Rscript compare.R
```
