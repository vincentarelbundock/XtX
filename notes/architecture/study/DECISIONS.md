# Decisions from the local workload study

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
bash "$s/sanitize.sh" candidate
```

The runner writes under `.arch/study`. The [summary script](summarize.py) reads the published TSVs in `results`. To regenerate tables and plots for an independent run, pass that run's data directory as its sole argument. Plotting requires Matplotlib.
