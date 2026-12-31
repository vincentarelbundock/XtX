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
