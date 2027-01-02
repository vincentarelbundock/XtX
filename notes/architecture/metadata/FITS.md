# Complete logistic fits with one and two factors

**Prepared fits had lower median times than main in 4 of 16 cases.**
All four used R with 200,000 observations. At five million rows main
had lower medians in both languages, with both formulas, at one and
four threads. Much of the difference remained after setup.

## Revision `b70041bd` against main

[Elapsed milliseconds](results/current-fits.tsv) include construction,
setup and all Newton steps through convergence. Main (`4f94fb5e`) uses
a block. Ordinary calls and prepared functions use `b70041bd`. The table
uses the default OpenBLAS timeout. Each cell is a median of six fits
over two rounds in opposite build order.

| Language | Rows | Factors | Main 1T | Ordinary 1T | Prepared 1T | Main 4T | Ordinary 4T | Prepared 4T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 200k | 1 | 86.6 | 107.5 | 73.6 | 38.5 | 92.7 | 23.5 |
| R | 200k | 2 | 99.8 | 136.1 | 94.0 | 45.6 | 108.5 | 33.0 |
| R | 5M | 1 | 1512.4 | 3450.2 | 1712.0 | 475.1 | 2997.7 | 533.7 |
| R | 5M | 2 | 1865.2 | 4325.1 | 2297.7 | 607.9 | 3580.1 | 709.4 |
| Python | 200k | 1 | 47.9 | 66.0 | 63.4 | 49.7 | 74.7 | 61.7 |
| Python | 200k | 2 | 60.0 | 57.7 | 83.4 | 47.6 | 61.1 | 146.1 |
| Python | 5M | 1 | 1071.3 | 1322.9 | 1452.5 | 684.5 | 1299.5 | 944.9 |
| Python | 5M | 2 | 1347.9 | 1848.1 | 1949.1 | 896.9 | 1628.6 | 1214.6 |

- **Setup and solve.** At five million rows with two factors and four
  threads, the prepared R fit spent 19.2 ms building, 48.1 ms setting up
  and 633.6 ms solving. Main spent 13.5, 26.7 and 569.3 ms. In Python
  those stages took 39.2, 31.4 and 1,142.7 ms prepared versus 25.1,
  9.9 and 862.5 ms on main. Stage medians need not add to total medians.
- **Memory.** In that case the process high-water mark was 761 MiB
  prepared and 628 MiB on main in R. Python used 559 and 483 MiB.
  This includes the runtime, data creation and warmup. See
  [the smaller fit study](OPERATIONS.md) for separate heap measurements.
- **Thread settings.** Repeating just the four-thread, 200k, two-factor
  case with `OPENBLAS_THREAD_TIMEOUT=1` changed Python's prepared median
  from 146.1 to 27.3 ms and main's from 47.6 to 26.1 ms. R went from
  33.0 to 32.7 ms prepared and 45.6 to 58.3 ms on main. These runs
  demonstrate sensitivity to the execution environment. They cannot
  assign the entire difference to the timeout or to numerical checks.
- **Accuracy.** The 288 timed fits and 36 additional fits in the timeout
  comparison followed the same trial sequence for each fixture. One
  factor took five accepted steps, two factors took six and both rejected
  two trials. The largest absolute coefficient gap was below 7.8 × 10⁻¹⁶
  and the largest scaled loss gap was below 2.2 × 10⁻¹⁶ against the first
  Python block fit on that fixture. See the independent sparse checks
  [below](#reproduce-the-comparison).

Use [the matching installations](PROFILING.md#repeat-the-current-comparison).
The commands below reproduce this table. Each worker uses the same
XtX and BLAS thread limit.

```sh
ulimit -c 0
set -eu
driver=notes/architecture/metadata/fits.py
unset OPENBLAS_THREAD_TIMEOUT
for n in 4 1
do
    python/.venv/bin/python "$driver" designP --threads "$n" --reps 3 --rounds 2
done
OPENBLAS_THREAD_TIMEOUT=1 python/.venv/bin/python "$driver" designP --threads 4 --rows 200000 --factors 2 --reps 3 --rounds 2
```

## Earlier comparison

**Prepared fits were faster than main in 4 of 16 earlier comparisons.** They were faster in R
at 200,000 rows with either factor count and either thread setting. Main
was faster in Python and in every five-million-row case. Compared with the
metadata starting point, prepared fit times fell by 26–73% across the 16 cases.

The table shows median milliseconds from construction through convergence
with the default OpenBLAS timeout. Main uses a block at `4f94fb5e`. Start
uses preparation at `3d540ce7`. The candidate uses preparation at `0c6a32c8`
for one thread and `fb426043` for four. The [measurements](results/fits.tsv)
also include ordinary calls, stage times, ranges, peak RSS and numerical gaps.

| Language | Rows | Factors | Main 1T | Start 1T | Candidate 1T | Main 4T | Start 4T | Candidate 4T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 200k | 1 | 79.4 | 116.7 | 68.0 | 38.2 | 60.8 | 23.6 |
| R | 200k | 2 | 99.9 | 201.9 | 95.0 | 46.2 | 131.0 | 37.5 |
| R | 5M | 1 | 1494.7 | 2819.9 | 1691.1 | 474.6 | 1422.7 | 561.6 |
| R | 5M | 2 | 1861.7 | 4834.0 | 2319.8 | 591.1 | 3002.8 | 817.1 |
| Python | 200k | 1 | 48.5 | 98.7 | 60.9 | 43.6 | 97.1 | 62.8 |
| Python | 200k | 2 | 59.6 | 171.1 | 84.8 | 49.0 | 190.3 | 140.3 |
| Python | 5M | 1 | 1070.5 | 2444.1 | 1486.9 | 688.9 | 1645.7 | 927.7 |
| Python | 5M | 2 | 1345.6 | 4125.6 | 2038.3 | 908.6 | 3078.2 | 1251.3 |

Ordinary calls also improved in all 16 cases, but took 1.03–5.93 times
as long as main's block. They beat preparation in three of the four
one-thread Python cases and at 200k with two factors in four-thread Python.

All 624 timed fits, including the sensitivity run, followed the same
trial sequence for each fixture. One factor took five accepted steps and
two factors took six. Both rejected two trials. Maximum absolute coefficient
and relative loss gaps were below 7.8 × 10⁻¹⁶ and 2.2 × 10⁻¹⁶ respectively.

Most of the five-million-row gap remained during the solve. For example,
in R with two factors and four threads, the prepared fit took 19 ms to build,
47 ms to set up and 747 ms to solve. Main took 13, 26 and 547 ms respectively.
Peak RSS was 762 MiB prepared, 628 MiB on main and 1,390 MiB ordinary.

### OpenBLAS sensitivity in the earlier comparison

A separate four-thread run set `OPENBLAS_THREAD_TIMEOUT=1` with `0c6a32c8`.
The intervening change to Gram diagonals does not enter this fit.
Python with two factors at 200k rows took 28.1 ms prepared and 23.5 ms
on main, compared with 140.3 and 49.0 ms above. At 5M rows those times
were 779.5 and 456.5 ms. The prepared fits beat main in the same two R cases.
These separate runs cannot isolate a cause for the timing changes.

## Reproduce the comparison

To reproduce the earlier comparison, start at the repository root. Use the archived installations under
`.arch/study/` from [the study build script](../study/build.sh). Use the
build names `main`, `meta0`, `designG` and `designF` for the four revisions
listed above, in that order. The last command repeats the comparison
without `meta0` to check sensitivity to the OpenBLAS setting.

```sh
ulimit -c 0
set -eu
driver=notes/architecture/metadata/fits.py
unset OPENBLAS_THREAD_TIMEOUT
python/.venv/bin/python "$driver" meta0 designG --threads 1 --reps 3 --rounds 2
python/.venv/bin/python "$driver" meta0 designF --threads 4 --reps 3 --rounds 2
OPENBLAS_THREAD_TIMEOUT=1 python/.venv/bin/python "$driver" designG --threads 4 --reps 3 --rounds 2
```

Use an otherwise idle Linux machine. Each worker runs alone through
[the study launcher](../study/launch.py) on CPUs 0, 2, 4 and 6. XtX,
OpenMP and BLAS receive the same thread count. The first round measures
main's block followed by ordinary calls and preparation on each listed
build. Even rounds reverse that order. Each worker verifies its installation
and discards one warmup fit. The defaults are one round and three timed fits.

[The Python study](../study/fit.md) supplies the weighted observations,
offsets, initial intercept of 3 and Newton solver. Its first worker writes
the same input columns for [the R solver](../fit.R). The formulas are
`~ x + f` and `~ x + f + g`, with 101 and 130 coefficients respectively.
Both solvers recompute the value and gradient on every trial. Only full
iterations request the Hessian. The driver checks the ordered sequence
of full, accepted and rejected evaluations against the first timed Python
block fit, including at least one rejection. The largest absolute coefficient
gap and the loss gap divided by one plus the absolute reference loss must
each be below 1e-9. After timing, the first worker checks its initial, first
rejected and final evaluations against an independent SciPy sparse design.

Raw TSV and `.medians.tsv` files appear under `.arch/study/factor-fits-*`.
Repeating the same build names, threads and size filters replaces that run.
The summary reports separate medians for each time and maxima for gaps
and peak RSS. Stage medians need not sum to the median total. The linked
table adds the fastest and slowest totals across two rounds of three fits.

- `build_ms` starts from the input frame and includes formula construction
  of the design on every fit.
- `setup_ms` includes masking, summing weights and creating the evaluator.
  For prepared fits it includes compilation and binding.
- `solve_ms` includes Newton steps, backtracking and recording the trajectory.
  `total_ms` measures all three stages directly.
- `peak_rss_kib` is the Linux process high-water mark through that fit.
  It includes the runtime, input creation, warmup and previous repetitions.
  Compare modes within a language. R loads the fixture, Python generates it.
  The independent sparse check runs after the last memory reading.
