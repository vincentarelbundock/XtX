# Scheduling checked grouped sums

**At 100,000 groups and four threads, the build with column scheduling
took 76–81% less time per checked sum.** It still took 1.77–3.00 times
as long as the old descriptive sum.

- H (`6119ca2d`) accumulated descriptive sums in row order. It could lose
  the unit in `2^60, 1, -2^60`.
- K (`86373915`) used the checked transpose shared with indicator products.
  Splitting rows required merging workers’ group totals.
- L (`2c1d2930`) kept the [same checks](../ARITHMETIC.md). A worker can
  now own a whole column and reuse one table of group totals. The
  [reducer](../../../c/src/reduce.c) still splits rows when the tables
  fit and that requires fewer updates and merges on the busiest worker.

## Milliseconds per call

Each cell averages the [two recorded medians](results/schedule.tsv).
Raw means a dense matrix. Design means a design built from that matrix.
Both reuse the same grouping.

| Language | Threads | Groups | Raw H | Raw K | Raw L | Design H | Design K | Design L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 1 | 100,000 | 3.43 | 10.22 | 6.50 | 3.47 | 10.39 | 6.66 |
| Python | 1 | 100,000 | 1.60 | 7.33 | 5.28 | 1.60 | 7.22 | 5.28 |
| R | 4 | 100,000 | 2.21 | 19.65 | 4.45 | 2.62 | 19.24 | 4.63 |
| Python | 4 | 100,000 | 1.01 | 15.62 | 3.02 | 1.05 | 15.54 | 3.01 |
| R | 1 | 64 | 1.50 | 4.34 | 3.53 | 1.60 | 4.39 | 3.61 |
| Python | 1 | 64 | 1.13 | 3.91 | 3.17 | 1.12 | 3.89 | 3.15 |
| R | 4 | 64 | 1.89 | 1.97 | 2.20 | 2.02 | 2.02 | 1.97 |
| Python | 4 | 64 | 0.98 | 1.44 | 0.88 | 1.04 | 1.34 | 0.87 |

On one thread L beat K in all eight cases but still took 1.89–3.30
times as long as H. With 64 groups and four threads, L beat H on both
Python inputs. R’s raw matrix took 11% longer than K on average. That
loss came from round B (1.98 to 2.47 ms). Round A went from 1.97 to
1.93 ms.

## Measurement

The [R](grouped_scores.R) and [Python](grouped_scores.py) scripts each
use seed 11 with their own generator, one million rows, three Gaussian
columns and shuffled balanced groups. They check a warm call against
`rowsum` or `np.add.at` within 1e-10 absolute error. Only the unweighted
`design_statistic` sum is timed. Setup and key coding are excluded.

Each round alternates the inputs for seven batches of three calls and
reports the median time per call across batches. Round A ran K, L, H,
with R before Python and one thread before four. Round B reversed the
order. XtX and BLAS used matching thread limits on CPUs 0, 2, 4 and 6.
Two rounds on one host cannot separate small scheduling effects from
run variation or isolate other changes between revisions.
