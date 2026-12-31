# What sharing buys and what accuracy costs

See the [latest factor measurements](FACTORS.md) and the
[broader accuracy checks](CONTRACT.md).
The figures below describe the earlier builds named here.

**Keep joint evaluation.** For one factor and five million rows, splitting
a bound logistic step into two calls added 42% in R and 31% in Python. There
was no compiler setup in either time. The new program still trails main on
several large factor problems. Full R fits won at 200,000 rows and lost
10.3% at five million. Matching main everywhere has not been established.

## Fits first

Medians in milliseconds including setup specific to the method, line
search and convergence. The factor runs start with an existing design and
include the objective's input preparation. The dense comparison starts
with the same numeric matrix. The [raw runs](fits.tsv) contain 288 timed
observations after the first round. A dash below means the comparison was
not run. Base and NumPy timings are from the draft process.

| Logistic fit, four threads | Main block | Draft prepared | Draft ordinary | Base R or NumPy |
| --- | ---: | ---: | ---: | ---: |
| R 200k, one factor | 39.54 | 25.83 | — | — |
| R 5M, one factor | 475.55 | 524.59 | — | — |
| R 20k × 128 | 128.08 | 75.70 | 87.20 | 158.59 |
| Python 20k × 128, restricted to four CPUs | 512.13 | 606.05 | 1,114.39 | 54.77 |
| Python 20k × 128, all CPUs available | 67.38 | 72.57 | 74.46 | 64.30 |

Main is `4f94fb5e`. The R factor rows use the latest `recheck` at
`da3c1a3c`. Dense rows use `d64e1b40`. The R factor
fits use [fit.R](../fit.R) with the matched formula, varying weights and
offset, a stressed starting point, and 17 repetitions. At 200k, setup was
0.40 versus 3.10 ms. At 5M it was 22.63 versus 36.11 ms. The latter
difference represents about 13.5 of the 49 ms total gap. Subtracting
medians is only illustrative. In each pair both solvers took the same
steps (six and five), rejected two trials and made 15 and 13 calls.
The largest absolute coefficient difference was below `3.89e-16`.

The earlier paired runs at `d64e1b40` measured 45.69 versus 27.36 ms
at 200k and 492.60 versus 533.30 at 5M. The direction held in both
experiments. The size of the 5M slowdown varied from 8.3% to 10.3%.

Dense fits used eight rounds of [R](../fit.R) and
[Python](../dense-fit.py). Even the same dense reference varied across
processes. For example, base R took 107 ms in the main run. Repeat on a
second host before ranking close cases.

## What changes when two answers are requested together?

Full warm logistic step, median milliseconds. Predict, compute the
sigmoid, residual and weights, then return score and weighted Gram.
The split column requests those outputs separately on the **same bound
function**. The plain comparison uses a pre-expanded numeric matrix.
Each language generates its own deterministic data. Compare across
methods within a language.

| Workload | Main block | Draft ordinary | Draft block | Prepared together | Prepared split | Plain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R 100 × 21 | 0.548 | 0.192 | 0.656 | 0.038 | 0.060 | 0.012 |
| Python 100 × 21 | 0.049 | 0.025 | 0.060 | 0.009 | 0.013 | 0.006 |
| R 200k, one factor | 0.991 | 3.945 | 1.438 | 0.698 | 0.908 | 121.04 |
| Python 200k, one factor | 0.392 | 1.671 | 0.698 | 0.597 | 0.794 | 55.26 |
| R 200k, two factors | 4.872¹ | 3.938 | 1.911 | 1.157 | 1.411 | 176.00 |
| Python 200k, two factors | 0.503 | 2.263 | 1.186 | 1.045 | 1.258 | 80.92 |
| R 5M, one factor | 14.07 | 101.97 | 18.67 | 16.68 | 23.75 | 2,887 |
| Python 5M, one factor | 10.13 | 57.71 | 17.57 | 17.37 | 22.83 | 1,419 |
| R 5M, two factors | 17.94 | 113.88 | 29.23 | 29.27 | 37.60 | — |
| Python 5M, two factors | 13.68 | 51.07 | 26.28 | 26.36 | 33.84 | — |
| R 20k × 128 | 6.10 | 7.49 | 7.31 | 5.74 | 6.40 | 18.22 |
| Python 20k × 128 | 5.71 | 80.12 | 34.84 | 5.33 | 6.33 | 5.89 |
| R 4k × 512 | 11.15 | 12.35 | 11.77 | 9.84 | 12.26 | 23.37 |
| Python 4k × 512 | 10.30 | 66.30 | 12.89 | 16.75² | 11.76 | 14.28 |

1. A 61-repetition isolated repeat of main measured **1.168 ms**.
   Treat this case as roughly tied with prepared execution.
2. In separate processes with 23 repetitions, the Python wide case took
   **10.58 ms together and 11.51 ms split**. Timing order can reverse
   this result. The isolated Python 128 block also took 5.23 ms.

Splitting repeats evaluation of some inputs, arithmetic and call setup.
It can introduce new memory traffic. These measurements cannot attribute
the difference uniquely to one cause. The [unrelated SQL
products](FUSION.md) isolate an important saving that survives even
when every mathematical expression is unique. One submitted program
does not imply exactly one physical pass, particularly for dense BLAS.

## Costs of safeguards and choice of threads

* In the experiment where all indicator sums used wide compensation, the
  five-million two-factor step took about 57.45 ms in R and 53.28 ms in
  Python. Packing the unit indicator and its correction and preserving
  both through the merge brought the corresponding primary runs to
  29.35 and 24.83 ms. The remaining gap to main also includes changes
  in execution strategy. It cannot all be charged to accuracy.
  [Faster rejected alternatives](../moments/README.md) lost a known
  residual. These were controls, never a production fast mode.
* Mapped and general reductions budget two long double slots per
  accumulated cell, including the correction. A mapped product can
  eliminate structural zeros and the opposite triangle. Packing a pair
  of doubles changes arithmetic and locality. It does not halve the
  total allocated scratch. The worker budget includes both slots.
* In the 5M one-factor primary measurements, draft workers running
  multiple methods peaked near 725 MiB in R and 456 MiB in Python.
  Separate plain runs peaked near 8,714 and 8,125 MiB. These are process
  high-water marks including inputs and libraries. No per-operation
  allocation claim follows. A single cold preparation was 130 ms in R
  and 7.1 ms in Python. Use the repeated setup numbers above for fits.
* [Output selection](../memory.sh) succeeded under a 3 GiB virtual
  memory limit at 24,000 columns, with peak RSS of 167 MiB in R and
  75 MiB in Python. A single requested Hessian would require 4.29 GiB.
  Skipping it matters even with no repeated expressions.
* A profile on the restricted Python 128 case placed 1.45 s of 18
  direct steps in 54 native executor calls, about 1.02 s through the
  weighted product. Four XtX and four BLAS threads restricted to four
  CPUs took 87.89 ms for an ordinary step. Keeping four XtX threads
  and requesting one BLAS thread took 6.79 ms. Allowing all 16 CPUs
  with both thread counts at four took 9.30 ms. Passive OpenMP waiting
  also changed 84.94 to 15.81 ms. The effect is real on this machine.
  A cause inside a particular BLAS or runtime is unproven. No global
  thread policy was changed. Track this separately in kata d4d6.

## Reproduction and limits

Run one worker at a time with no other heavy jobs. The [benchmark
guide](Benchmarks.md) explains how to select installations. The
[step records](steps.tsv) retain all 254 summaries with raw timings,
including sensitivity runs. Run from the repository root on Linux.

```sh
ulimit -c 0
THREADS=4 OUTPUTS=full METHODS="dispatch block prepared split" REPS=21 \
    taskset -c 0,2,4,6 bash notes/architecture/bench.sh f fg 128 512
THREADS=4 OUTPUTS=full METHODS="dispatch block prepared split" REPS=7 \
    taskset -c 0,2,4,6 bash notes/architecture/bench.sh f5 fg5
```

* Hardware affinity was four logical CPUs except where specified.
  XtX and BLAS were each asked for four threads. R 4.5.3, Python 3.15.3,
  NumPy 2.6.0 and SciPy 1.18.1. One machine, simulated data. Formula
  designs have a numeric covariate and 100 levels, with 30 levels in
  a second factor when present. Widths are 101 and 130.
* `primary` compares main with `d64e1b40`. For the eight large factor
  rows, the draft columns use `final_factors` at `da3c1a3c`, after the
  score, weighted dispatch and multi-response fixes. `pre_adapter` at
  `b4e2c1f8` retains the previous measurement. The largest swing was
  Python 5M one factor, with the prepared step taking 14.72 ms in the
  preceding run. The compiled function itself did not change between
  those runs. Treat that gap as measurement uncertainty.
* Within each worker the order alternates after the first call. Primary
  repetitions were 101 for tiny, 21 for medium and dense, 11 for large.
  The factor rerun used 21 and seven. Plain used 51, seven and three.
  Builds ran separately. There are no randomized cross-build confidence
  intervals here. Use the individual times to inspect noise.
* First outputs in the timing workers were compared with a local
  reference. Largest scaled gap across the records was `1.28e-13`.
  Large factor references reuse XtX to avoid an expanded matrix, so
  these checks complement the [independent oracle](NUMERICS.md).
  The performance workload uses moderate predictors. Use the
  opposite-tail formula for extreme logistic predictors.
