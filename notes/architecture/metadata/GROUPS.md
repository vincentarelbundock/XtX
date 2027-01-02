# Grouping and factor products before consolidation

The [current comparison](CHECKED.md) covers the shared checked reduction.
The measurements below predate that change.

**The numeric-key target passed in both languages.** With groups already
coded, descriptive sums and ordinary means also beat main on one thread.
R weighted means lost speed on prebuilt groups. Checked indicator products
cost substantially more than descriptive sums.

These [production measurements](results/groups.tsv) compare main
(`4f94fb5e`), the metadata starting point (`3d540ce7`) and the candidate
(`6119ca2d`). They describe the summation rules at that revision.
Times are milliseconds, averaged over two [rounds](PROFILING.md) in reverse
build order. Each round reports a median of five warm calls. Ratios divide
these averages. The TSV preserves both rounds, including separate setup,
execution and retained memory where measured.

## A, B and D. Coding and descriptive statistics

One thread, one million rows, three matrix columns, 100,000 groups.
The target is raw sum divided by recoded sum ≤ 1.5. Both calls include
coding the numeric keys. The remaining columns reuse a grouping.

| Language | Order | Raw sum | Recoded sum | Ratio | Coded sum | Mean | Gᵀ M | Gᵀ X |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R | sorted | 10.47 | 10.98 | 0.95 | 2.12 | 2.42 | 11.62 | 11.57 |
| R | shuffled | 12.39 | 12.50 | 0.99 | 2.83 | 3.37 | 10.24 | 11.00 |
| Python | sorted | 6.28 | 6.49 | 0.97 | 1.77 | 1.95 | 10.35 | 10.29 |
| Python | shuffled | 10.71 | 10.82 | 0.99 | 1.67 | 1.91 | 6.08 | 5.98 |

G is the grouping, M the matrix and X its design. The indicator products
use `crossprod(g, M)` or `g.T @ M` and the same operation on X.
They checked cancellation. The descriptive sum added
in row order. For example, the two routes gave 1 and 0 respectively on
`2^60, 1, -2^60`. Compared with a coded sum, the checked routes took
3.57–5.83 times as long at one thread and 5.59–13.81 times at four.
With shuffled keys both checked routes slowed down at four threads.

- Every one-thread numeric ratio was below 1.02 even before averaging.
  For shuffled keys, R's ratio fell from 2.57 on main to 0.99. Python
  stayed near 0.99. Raw R sums with shuffled factors fell from 91.16 to
  8.60 ms and strings from 273.54 to 27.28 ms. Shuffled strings still
  took 112.82 ms in Python. Integer keys have gaps. At four threads,
  coded R sums with sorted strings rose from 1.63 ms on main to 1.81 ms.
- With shuffled numeric keys, one-thread R weighted means fell from
  66.36 to 24.13 ms raw but rose from 10.50 to 15.07 ms coded. Coded
  weighted means across both orders and numeric and factor keys took
  1.44–2.03 times main in R and 0.51–0.68 times main in Python. The
  [R](../../../r/inst/tinytest/test_group_contract.R) and
  [Python](../../../python/tests/test_group_contract.py) checks count
  key coding calls independently of timing.

## G. Reusing a grouping

For shuffled numeric keys on one thread, creating a grouping directly
from the matrix took 9.46 ms in R and 8.72 ms in Python. Binding an
already owned design took 12.19 and 8.59 ms with raw keys, versus 0.11
and 0.005 ms with the grouping. Binding retained about 4.8 MB with raw
keys in either language, versus 0.80 MB in R and 1.1 kB in Python with
a live grouping. Creating the owner cost 4.16 and 1.54 ms respectively
and retained 24 MB. The grouping retained 5.2 MB, up from 4.8 MB on
main. The heap deltas exclude untracked native storage.

Executing the bound score took 19.16 ms in R and 11.76 ms in Python,
down from 33.41 and 24.91 ms at the starting point. Four threads took
23.86 and 22.24 ms on these same shuffled keys.

## F and H. Sharing partitions

Signed weighted Grams on existing 200,000-row designs with 64 levels.
Shared uses `~ x * f`, distinct uses `~ x + f + x:g`, and contrast uses
sum contrasts for the shared factor.

| Language | Threads | Main shared | Shared | Main distinct | Distinct | Main contrast | Contrast |
|---|---:|---:|---:|---:|---:|---:|---:|
| R | 1 | 0.72 | 1.53 | 0.98 | 2.90 | 0.78 | 2.30 |
| R | 4 | 0.42 | 0.60 | 0.66 | 1.04 | 0.46 | 0.79 |
| Python | 1 | 0.64 | 1.35 | 0.79 | 2.28 | 0.69 | 1.89 |
| Python | 4 | 0.51 | 0.41 | 0.55 | 0.79 | 0.43 | 0.85 |

Shared beat distinct in all four comparisons. Even so, only the four-thread
Python shared case beat main here. Including construction it took 2.83
versus 2.42 ms. At the metadata starting point the one-thread contrast
product took 81.58 ms in R and 76.65 ms in Python. The distinct R case
worsened from 2.48 to 2.90 ms. This fixture covers signed contrasts,
leaving arbitrary real-valued encodings unmeasured.

[Separate instrumented builds](PROBES.md) measured one decode per row.
For a grouped score and Gram at 64 levels, sharing the grouping reduced
cells per worker from 20,480 to 896 and peak scratch from 987,968 to
47,936 bytes at four requested threads. See the [route audit](../audit/DELETION.md)
for removed paths and remaining distinctions.

## C and E. Variance and standard deviation

The compensated two-pass algorithm remains in production. Times below
reuse numeric groups. Speedup compares main with the candidate at one thread.

| Language | Order | Variance 1T | Variance 4T | SD 1T | SD 4T | SD speedup |
|---|---|---:|---:|---:|---:|---:|
| R | sorted | 16.34 | 9.93 | 16.76 | 9.91 | 1.27 |
| R | shuffled | 29.95 | 27.65 | 30.14 | 28.86 | 1.05 |
| Python | sorted | 13.95 | 7.87 | 14.22 | 7.96 | 1.28 |
| Python | shuffled | 26.32 | 24.07 | 26.49 | 24.46 | 3.62 |

Only shuffled Python exceeded the threefold goal against main. Its
starting point was already at 33.75 ms. No case tripled against that
revision. Whole-column parallelism is worth keeping for sorted inputs.
Four threads gave 1.65–1.79× speedups for variance and SD there, but only
1.04–1.09× on shuffled inputs. Three columns permit at most three column
workers. The [one-pass experiment](variance/README.md) records numerical
errors and replay counts separately.
