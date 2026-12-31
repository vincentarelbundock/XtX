# Decisions from the local workload study

[Continuous formula benchmarks and the eight-response regression](continuous.md) cover the later explorer run and the change to cancellation screening.

The baseline and methodology are in the [study overview](README.md). Compare `63eaacdf` with `1051df11` on the same machine. **All ratios here divide previous time by revised time.** A ratio above one is faster. The comparison to main in the overview answers a separate question.

## Adopt whole-column grouped sums

The Python design method used indexed addition in a loop over chunks. The same package already sent grouped raw arrays to C. The design now uses that reducer directly when it can read contiguous doubles without copying. An ordered mode prevents row splitting and partial sums, so a sequence of 1e16, −1e16, 1 spanning an accumulation boundary still returns 1. The R design method now permits multiple workers across columns. It retains the existing partial-sum cadence and keeps a single column on one worker. Weighted, scaled and noncontiguous fallbacks retain their own semantics. No new size threshold or extra packed matrix is needed.

## Adopt validation reuse and direct consumption of supplied weights

Only private, range-checked snapshots can skip rescanning their matrix. The owner marker is lost on R serialization. Restored arrays and borrowed inputs retain validation. The range of weights is checked every time. Unweighted products keep their BLAS shapes. Weighted products retain the exceptional rescaling, symmetry, cancellation and wide retry paths. A full-length real weight vector can be read directly for any number of outputs. Other expressions still use the shared buffer budget. A call with all results complete skips the row loop.

[Before](results/diag-base-4.txt) and [after](results/diag-candidate-4.txt), the same 32771-row score and weighted Gram issue ten matrix multiplies. The duplicate weighted output shares one contraction. Staged input bytes drop from 262168 to zero. Estimated direct scratch high-water falls from 2362408 to 2097944 bytes. This leaves the p-column scaled strips and the compensated score in place. Instrumented and uninstrumented R outputs, including a wide retry, matched byte for byte within and across builds at each of one and four workers.

## Four paired dense inputs

Each input has two processes per build in ABBA or BAAB order, with five warm observations per process. Use each process median, take the midpoint within each arm, then sum milliseconds across the four inputs. The table gives the speedup for **one call per input**, with no weighting for presumed real-world frequency. The [full summary](results/focus-summary.tsv) includes CPU times, equal-input geometric means, worst absolute changes and descriptive 95% bootstrap intervals resampling the four matched input blocks. Four inputs from one machine give little information about portability.

| Work | Python 1 | Python 4 | R 1 | R 4 |
|---|---:|---:|---:|---:|
| Group sum | 9.52× | 22.13× | 0.97× | 2.44× |
| Prepared unweighted Gram | 1.24× | 1.21× | 1.23× | 1.37× |
| Prepared weighted Gram | 1.14× | 1.08× | 1.20× | 1.09× |
| Both Grams | 1.18× | 1.14× | 1.26× | 1.23× |
| Prepared weighted Gram and score | 1.09× | 1.02× | 1.11× | 1.10× |
| Ordinary weighted Gram control | 1.01× | 0.99× | 1.00× | 1.03× |

The single-worker R group total rose from 16.52 to 17.07 ms. The worst individual loss was 0.44 ms. The four-worker Python joint total fell from 22.57 to 22.17 ms, with a speedup interval of 0.98–1.07. Count that as inconclusive. The ordinary control still checks its borrowed matrix. The code changes together add 20 net lines of maintained production code, counting canonical C once.

## Complete workloads

### Repeated dense algebra

The four-worker Python diamond on an owned 16385 × 16 matrix returns a loss, score and Gram. The same source on an ordinary design took 7.16 ms for 25 different coefficients. Splitting the requested outputs into three calls to the bound function took 6.40 ms. One joint call per coefficient took 5.01 ms warm, or 5.43 ms including compilation and binding. The corresponding baseline times were 7.31, 7.12, 5.75 and 6.26 ms. This exploratory loop has two repetitions. A different design changes the economics. The one-worker factor loop took 5.73 ms including preparation versus 4.89 ms for ordinary algebra.

### Python factor fits against main

[Matched full fits](results/blas-candidate-4.tsv) use four XtX workers and one BLAS thread. Milliseconds include construction, fixed inputs, rejected trials and convergence. The bars use the median time to each stage boundary. Process peak RSS is the largest over the arm, including checks and prior iterations.

| Rows, factors | Main ms | Prepared ms | Extra time | Main / prepared peak MiB |
|---|---:|---:|---:|---:|
| 200k, one | 16.77 | 19.31 | 15% | 179 / 178 |
| 200k, two | 20.82 | 26.08 | 25% | 185 / 186 |
| 5M, one | 337.60 | 401.89 | 19% | 464 / 541 |
| 5M, two | 434.27 | 566.04 | 30% | 491 / 560 |

![Construction, setup and solver elapsed time in complete Python fits](results/fits.png)

The largest loss is 132 ms. About 12 ms is incremental setup and 120 ms is in the solver including the objective calls. Identical sequences of accepted and rejected trials rule out a different iteration count. Maximum absolute differences across trials were below 3.5e-12 for coefficients, 1.9e-7 for objective values, 3.0e-8 for gradients and 1.1e-8 for Hessian entries. Every trial passed the [scaled checks](fit.md). This measures the entire difference between implementations. It cannot price the accuracy safeguards alone.

### Coverage and variability

The [comparison table](results/comparisons.tsv) contains 1046 matched configurations including controls. The [raw records](results) retain the cold calls, requested and resolved thread limits, construction, preparation, coding, CPU and cumulative peak RSS. The per-input median uses warm observations. Each input has one process per build outside the focused trials. The broad replays ran at different times, so use the paired measurements above for adoption.

| Split | Configurations | Python equal calls / equal log weights | R equal calls / equal log weights |
|---|---:|---:|---:|
| Dense paired | 96 | 1.75 / 1.82 | 1.17 / 1.24 |
| Held out | 180 | 1.76 / 1.99 | 1.06 / 1.03 |
| Pilot and controls | 360 | 1.52 / 1.43 | 1.02 / 1.01 |
| Scaling | 270 | 1.91 / 1.37 | 0.99 / 0.98 |
| Irregular shapes | 140 | 1.84 / 1.28 | 0.89 / 0.99 |

Equal calls sums one call per cell. Equal log weights gives every cell the same weight in a geometric mean. Neither represents typical usage. Timing outliers on unchanged structured operations inflate several ratios, especially in the held-out Python panel. Dense held-out group sums alone show 12.5× in Python and 1.31× in R with one call per cell. The [R checks](extended.md) retained identical reported checksums on all 342 observations across builds, including zero absolute error in both cancellation sequences. The largest checked scaled error in the held-out panel was below 1.23e-13.

![Grouped sums by requested workers and time saved across matrix sizes](results/groups.png)

The initial four-worker million-row replay at width 128 measured Python group sums at 1019.35 and 18.28 ms, with process CPU time falling from 1016.78 to 72.06 ms. R fell from 47.39 to 39.76 ms while CPU time rose from 46 to 114 ms. Extra CPU for lower elapsed time is a real cost. The scaling panel includes an eight-worker R loss and has only two warm observations per arm.

## Decisions against other changes

- **Reject** a direct switch to the default parallel group sum in Python. It regroups additions at intervals and may split one column across workers. The exact-order contract is more important than splitting that column.
- **Reject** skipping range checks on arbitrary read-only arrays, incoming weights or deserialized payloads. Aliases and changing scale can invalidate the inference.
- **Defer** indexing the row compiler. For the Python diamond on an owned 16385 × 16 input, the baseline four-worker run measured about 0.3 microseconds for the C packet, 193 microseconds for public compilation and 15 microseconds for a primed bind. A borrowed bind cost 374 microseconds. Repeated outputs already lower to one root. No cost model derived from one host is justified.
- **Defer** switching the score to an ordinary BLAS dot product, packing all general accumulators or changing summation intervals. The new [joint profile](results/candidate-joint.txt) shows the compensated row loop remains expensive. The measurements do not establish equivalent error or a transferable gain for a replacement.
- **Defer** alternate scheduling floors, selected-product and sparse quadratic thresholds. The [earlier threshold trials](../../optimization-audit/thresholds/README.md) and current shape probes are development evidence. No new selector, solver tolerance or worker default was fitted. A fresh factorial ablation of all historical constants, a second machine, quota tests and a full covering array over storage types remain outside this pass.

### Which changes held up

The [follow-up](results/repeat-summary.tsv) covers 120 comparisons on ten existing inputs. It includes both directions of unexpected changes. Each build runs twice in randomized ABBA or BAAB order, five warm measurements per process. Keep these separate from the broad panel because the cases were selected after seeing that panel. The largest scaled error was below 9.4e-13.

| Four workers, one BLAS thread | Previous ms | Revised ms |
|---|---:|---:|
| Python, 1M × 128, dense grouped sum | 1008.58 | 17.50 |
| R, 1M × 128, dense grouped sum | 48.65 | 17.87 |
| Python, 1M × 128, prepared Gram and score | 232.32 | 226.36 |
| R, 1M × 128, prepared Gram and score | 258.82 | 242.24 |
| Python, 1M × 128, separate calls | 233.88 | 234.47 |
| R, 100k × 128, separate calls | 31.68 | 31.21 |
| Python, 1M × 128 interaction, eight responses | 19.21 | 18.17 |

The two separate-call losses above 30 ms in the pilot did not recur. The 1M dense grouped sum consumed about 1006 versus 70 CPU ms in Python and 49 versus 72 CPU ms in R. At 65537 × 64, R group sums went from 2.28 to 2.50 ms at eight workers and 2.53 to 2.69 ms at the default. These small slowdowns and added CPU cost are the price of allowing the existing worker policy to parallelize columns. There is no new machine-specific cutoff.

One short-wide Python weighted Gram had the largest loss in the confirmation panel, 4.71 to 13.08 ms. The revised process medians were 21.07 and 5.08 ms. The two reference process medians were 4.77 and 4.65 ms when rounded to two decimals. See the [individual observations](results/repeat.tsv). Timing variation also affected unchanged factor kernels. No speedup claim for those kernels is based on this panel.

[Two fresh seeds](results/wide-summary.tsv) each used 11 warm observations in each of four processes per host at 1024 × 512. The Python ordinary weighted Gram measured 4.95 versus 4.69 ms and 4.95 versus 4.80 ms. The large initial Python loss did not repeat. The R control measured 6.29 versus 6.22 ms and 4.62 versus 6.46 ms. The latter regression remains unresolved. This is the borrowed-design control, where the range checks still run. The evidence does not justify a new short-wide route.

## Verification

The timed implementation at `1051df11` passed 29062 R checks in 160 files, with no worker exceptions. Python reported 4812 passed, 344 skipped and 83 warnings. The R launcher used four workers, with two XtX threads per worker and an exception log. The Python launcher used three pytest workers, two XtX threads each and an OpenMP limit of four. The default-thread issue previously seen under an OpenMP limit of two was outside this change.

The two bindings agreed on 2800 results across 50 seeds in memory and DuckDB. Both estimator checks, the exact-rational review and the disposable XtX.fit rehearsal passed. Independent dense and factor checks had maximum scaled discrepancies below 1.1e-15 and 1.9e-16 respectively. The near-collinear check remains less accurate. With condition number about 28119 it measured scaled gaps of 1.58e-7 in R and 1.86e-8 in Python. The sanitizer build exercised the C core through Python with address and undefined-behavior checks, leak detection off, 131 tests passed and one database test deselected.

The separate R interrupt check found a missed poll between batches of structured response columns. At one and four workers the 30000-response product exceeded its deadline and finished before the host regained control. In `d01018a9` the calling thread polls between completed batches after releasing scratch. The timed panels use at most eight simultaneous responses in their core comparisons. The extra poll applies only when there is another batch after the first 128 columns.

The [one-worker](results/interrupt-1.txt) and [four-worker](results/interrupt-4.txt) reruns passed the response test and 17 other probes. The original group contrast input was too fast to time, so the separate probe repeats the levels 128 times and passed at both settings. Python delivered two signals before the large product finished and then returned the expected 129-column product. After this last production change the targeted checks covered 5010 R results and 208 Python tests. All 2800 cross-language comparisons and 131 sanitizer tests passed again, as did the Python signal and recovery probes under sanitizers. The full suites above cover the preceding optimization build.

## Reproduce the candidate

After the commands in the [overview](README.md), run sequentially from the same shell. Use a clean checkout of the candidate or a later revision containing the study scripts. Keep the frozen packages in distinct directories.

```sh
bash "$s/build.sh" 1051df11 candidate
bash "$s/diagnose.sh" candidate
for t in 1 4; do
    cmp ".arch/study/base-$t.rds" ".arch/study/candidate-$t.rds"
done
bash "$s/sample.sh" candidate
"$py" "$s/run.py" pairs focus base,candidate,candidate,base 5
"$py" "$s/run.py" held hold base,candidate 3
"$py" "$s/run.py" replay pilot candidate 3
"$py" "$s/run.py" scaling scale candidate 2
"$py" "$s/run.py" shapes shape candidate 2
"$py" "$s/supplement.py" candidate trace extra blas
"$py" "$s/run.py" repeat repeat base,candidate,candidate,base 5
"$py" "$s/run.py" wide wide base,candidate,candidate,base 11
bash "$s/sanitize.sh" candidate
bash "$s/build.sh" d01018a9 final
export R_LIBS="$PWD/.arch/study/final/lib"
export PYTHONPATH="$PWD/.arch/study/final/src/python/src"
export OMP_NUM_THREADS=4
for t in 1 4; do
    Rscript --vanilla tools/check-interrupts.R "$t"
    Rscript --vanilla "$s/interrupt.R" "$t"
    "$py" "$s/interrupt.py" "$t"
done
"$py" tools/compare-languages.py
bash "$s/sanitize.sh" final
```

The runner writes under `.arch/study`. The [summary script](summarize.py) reads the published TSVs in `results`. To regenerate tables and plots for an independent run, pass that run's data directory as its sole argument. Plotting requires Matplotlib.

## Keep the factor product range check

The weighted fit gives one row in five zero weight. Profiling put the
compensated product and its range check among the hottest instructions.
Neither five-million-row fit triggered retries. We rebuilt the tile object
from `d01018a9` changing only the condition in `add_dot`. Variant `lim`
replaces `fabs(p) > hi || (fabs(p) < lo && a && b)` with
`(fabs(p) > hi) | ((fabs(p) < lo) & (fabs(a) > 0) & (fabs(b) > 0))`.
Both retain the same fallback and compensation order. Precomputing
the product pairs or splitting indicator accumulators gave no additional
benefit in the one-worker screen.

Pooled warm medians in milliseconds on four pinned CPUs with four XtX
workers and one BLAS thread requested. Run [weighted fits](results/factor-fits.tsv)
as in [fit.md](fit.md) with `--method prepared --blas 1`, original, candidate,
candidate, original. Each process ran one cold fit then five at 200k or
three at 5M. [Ordinary steps](results/factor-steps.tsv) ran in the opposite
order with `../bench.R` and `../bench.py`, `METHODS=prepared OUTPUTS=full`,
case `f5` or `fg5`, 5000000 rows and 21 warm calls per process.

| Workload | Rows | Factors | Original | All comparisons |
|---|---:|---:|---:|---:|
| Python fit including construction | 200k | 1 | 20.87 | 18.60 |
| Python fit including construction | 200k | 2 | 26.17 | 24.98 |
| Python fit including construction | 5M | 1 | 397.74 | 389.38 |
| Python fit including construction | 5M | 2 | 564.23 | 535.11 |
| Python step | 5M | 1 | 14.21 | 14.42 |
| Python step | 5M | 2 | 21.27 | 21.79 |
| R step | 5M | 1 | 15.07 | 15.25 |
| R step | 5M | 2 | 25.20 | 25.36 |

All fit traces passed the checks against main with identical reported
errors between variants. The largest fit saved 29 ms, but both Python
control processes spent an extra half millisecond per ordinary two-factor
step. Smaller changes are hard to distinguish with two processes per arm.
Keep the original kernel. Adding a selector for the fraction of zeros
would complicate the common path for a modest gain.
