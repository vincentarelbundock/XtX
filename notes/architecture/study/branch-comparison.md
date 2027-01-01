# What changed against main

The reusable program had lower medians in four of six zero-start logistic
fits and all six fits with a difficult starting value. Single calls
behaved differently. The dense weighted product improved substantially.
Factor and interaction weighted products lost time in both languages.
See the [execution audit](../audit/REMAINING.md) for the paths that changed.

Throughout the comparison, **main → branch** means `4f94fb5e` → `1086f9fa`.
Each time is a median in milliseconds. One machine, four XtX threads
and four BLAS threads on the same four physical cores. Each comparison
uses two fresh processes per revision, in opposite order, with one
warm-up and five measured calls per process. Both builds passed the
same dense reference checks. Differences of a few percent can be noise.

## Complete fits

Each fit builds the design from in-memory inputs, sets up the evaluator,
then runs Newton iterations with a solve and a backtracking line search.
The difficult start sets the first coefficient to 3. Every line search
requests only the loss. The zero start provides a second measurement with
fewer evaluations. The last two columns count accepted steps / rejected
trials. These counts agreed across revisions on every run.

| Host | Design | From zero | Difficult start | Zero steps / rejects | Difficult steps / rejects |
| --- | --- | ---: | ---: | ---: | ---: |
| R | Mixed | 22.4 → 10.6 | 211 → 41.4 | 3 / 0 | 11 / 37 |
| R | Interaction | 21.8 → 12 | 182 → 47.8 | 3 / 0 | 14 / 25 |
| R | Dense | 35.9 → 29.4 | 45.4 → 36 | 3 / 0 | 4 / 2 |
| Python | Mixed | 9.84 → 10 | 50.6 → 37.5 | 3 / 0 | 11 / 37 |
| Python | Interaction | 10.5 → 10.5 | 63.7 → 45.8 | 3 / 0 | 14 / 25 |
| Python | Dense | 20.6 → 19.2 | 26.3 → 24.9 | 3 / 0 | 4 / 2 |

Both hosts use the same stable logistic loss and derivatives, sharing
`exp(−abs(η))` as in the earlier weighted [fit study](fit.md). The first
trial with direct `log1p(exp(η))` overflowed during a line search and the
prepared evaluator rejected the nonfinite intermediate. No tolerance or
finite-value guard changed to accommodate that trial. The final measured
workload uses stable expressions on **both** revisions. Main runs
`design_fuse()` and the branch compiles and binds inside each fit.

## Ordinary algebra with a prebuilt design

| Host | Design | Xβ | Xᵀy | XᵀWX |
| --- | --- | ---: | ---: | ---: |
| R | Mixed | 0.769 → 0.685 | 0.275 → 0.366 | 0.628 → 1.02 |
| R | Interaction | 0.52 → 0.549 | 0.238 → 0.416 | 0.432 → 1.2 |
| R | Dense | 0.984 → 0.652 | 0.846 → 0.859 | 18.8 → 3.4 |
| Python | Mixed | 0.159 → 0.152 | 0.127 → 0.217 | 0.196 → 0.807 |
| Python | Interaction | 0.236 → 0.199 | 0.154 → 0.115 | 0.283 → 1.13 |
| Python | Dense | 0.313 → 0.532 | 0.191 → 0.86 | 323 → 2.83 |

All designs have 128 columns. Mixed and interaction have 100,000 rows and
use `~ x + b + f` and `~ x * f` respectively. Dense wraps a 20,000-row
numeric matrix directly. The explorer uses a matrix-valued formula term,
different row counts and ordinary penalized fits. Its charts compare XtX
with base R or NumPy. This study isolates changes within XtX.

## Peak heap and total allocations

Values are decimal MB. One separate warm call per case with jemalloc
reports the peak extra heap and total allocated bytes on the calling
thread. Worker allocations and storage already held by the runtime are
outside this measure. A garbage collection can free some earlier
allocations during the call. See the [measurement protocol](../../../website/benchmarks/profile/README.md#memory).

| Host | Design | Zero peak | Zero allocated | Difficult peak | Difficult allocated |
| --- | --- | ---: | ---: | ---: | ---: |
| R | Mixed | 37.6 → 5.76 | 38 → 21.4 | 37.6 → 8.99 | 480 → 24.9 |
| R | Interaction | 30.9 → 6.36 | 31 → 22.2 | 37.6 → 16.5 | 354 → 32.4 |
| R | Dense | 10.2 → 32.6 | 10.2 → 48.5 | 15.7 → 35.5 | 15.7 → 51.4 |
| Python | Mixed | 5.5 → 3.3 | 33.2 → 5.99 | 5.51 → 3.3 | 422 → 9.3 |
| Python | Interaction | 4.69 → 3 | 30.9 → 6.3 | 4.69 → 3 | 345 → 16.4 |
| Python | Dense | 2.91 → 23.7 | 16.4 → 32.7 | 2.91 → 23.7 | 24.4 → 35.7 |

Dense fits pay for holding a validated copy. That copy can be reused
when several functions bind to an explicitly owned input. Reusing a
snapshot is excluded from these end-to-end times.

Whole-process peak resident memory in MiB comes from Linux VmHWM.
Each number is the larger peak of two timing workers for that layout,
including imports, fixtures, earlier operations, verification and fits.
It cannot be attributed to any single call.

| Host | Design | Peak RSS (MiB) |
| --- | --- | ---: |
| R | Mixed | 272 → 248 |
| R | Interaction | 269 → 253 |
| R | Dense | 277 → 281 |
| Python | Mixed | 178 → 177 |
| Python | Interaction | 174 → 175 |
| Python | Dense | 172 → 191 |

## Cost of taking ownership

The following measurements use just the branch. After warming the
source binding, each trial binds the source, takes a new snapshot with
`design_own()`, then binds two different compiled functions to the same
snapshot. Times are separate medians in milliseconds over nine trials.
Compilation and evaluation are outside the timer.

| Host | Design | Source bind | Own once | First bind | Other function |
| --- | --- | ---: | ---: | ---: | ---: |
| R | Matrix 100k | 23.6 | 25.2 | 0.128 | 0.0347 |
| R | Mixed 100k | 0.182 | 0.405 | 0.0498 | 0.0296 |
| R | Mixed 5M | 0.187 | 17.3 | 0.112 | 0.0325 |
| Python | Matrix 100k | 10.6 | 10 | 0.0227 | 0.00527 |

The R matrix is the borrowed term `~ 0 + Z`. Python uses a borrowed
Fortran-order array. The R mixed designs already have private model-frame
vectors and a warm cache. Explicit ownership isolates a new copy even
from the source design. Ordinary binding to these warm mixed designs
is cheaper. The snapshot is useful when a long-lived collection of
functions must see the same values from a potentially changing source.
Fresh inputs supplied at binding still have their own cost. Grouping is
also done at binding time.

## Isolating the prediction changes

Here the comparison is **previous safeguards → same safeguards with
faster prediction** (`d6d69dda` → `9dd5c0b9`), separate from main.
The mixed and interaction designs use 100,000 rows and 128 columns.
Two processes per build in alternating order each measured 17 batches.
The prepared step computes a score and information. This logistic fit
uses the explorer's prebuilt design and ordinary products.

| Design | Operation | R 1 thread | R 4 threads | Python 1 thread | Python 4 threads |
| --- | --- | ---: | ---: | ---: | ---: |
| Mixed | Prediction | 0.578 → 0.564 | 0.439 → 0.448 | 0.163 → 0.122 | 0.0476 → 0.0381 |
| Mixed | Prepared step | 2.04 → 2.02 | 1.09 → 0.568 | 1.95 → 1.91 | 0.558 → 0.524 |
| Mixed | Logistic fit | 14.7 → 14.6 | 13.2 → 12.6 | 8.71 → 8.66 | 4.86 → 4.17 |
| Interaction | Prediction | 0.655 → 0.585 | 0.508 → 0.395 | 0.229 → 0.188 | 0.0633 → 0.0531 |
| Interaction | Prepared step | 2.37 → 2.32 | 1.15 → 1.16 | 2.19 → 2.15 | 1.02 → 1.33 |
| Interaction | Logistic fit | 15.1 → 15 | 11.7 → 12 | 9.8 → 9.83 | 5.06 → 5.01 |

The leading intercept initializes both sums. For an indicator, each row
adds one coefficient or skips the omitted level. A vectorized check
lets a clean panel skip the scalar retry loop. The number and order of
terms, the error estimate, nonfinite detection, underflow test and
compensated wide retry are unchanged. Variation between processes was
large for some four-thread calls. Use the paired data here to interpret
changes since the [earlier measurements](accuracy-cost.md).

## What the refreshed explorer shows

The [published measurements](../../../website/explorer/results.csv) use
`7fbd1588`, before the later Python hardening of explicit snapshots. The
explorer measures ordinary fits on prebuilt inputs or with construction
and compares XtX with base R and NumPy. It does not compare branches.
The mixed prebuilt design at 100,000 × 128 took 0.040 ms for four-thread
Python prediction and 4.20 ms for its logistic fit. R prediction took
0.322 ms with one thread. The [paired runs](#isolating-the-prediction-changes)
are a better estimate of the effect of the change itself.

On that design, a four-thread weighted Gram used 103 MB peak extra heap
in each dense baseline, 1.14 MB in XtX R and 0.131 MB in XtX Python.
The memory view shows the peak and exposes cumulative bytes and time
in each tooltip. In 233 of 8,832 measurements the calling thread had no
measurable increase above its starting heap. Zero can reflect reuse,
releases or work done elsewhere. It does not imply zero memory use.

All 73,380 timed batches were measured separately from memory. Across
the 8,832 entries the largest scaled error against the base R reference
was 8.70 × 10⁻¹² or less. The same grid was checked in the built page
across all three metrics and both thread settings.

## Accuracy and reproduction

The largest entrywise error divided by `1 + abs(reference)` in the
main comparison was 8.1e-13. The [independent dense calculation](comparison.py)
expands factors directly, checks predictions, scores and weighted Grams,
and solves from zero using a separate loss formula. The difficult start
also checks its initial derivatives. Ordinary and prepared products have
an additional [exact rational oracle](../audit/oracle.py). These checks
cover the tested inputs. Nested cancellation can still defeat the
compensated sum. See the [numerical limits](../audit/NUMERICS.md).

Use [build.sh](build.sh) to create archives named `main` and `lab14b`
at the revisions above. Set `XTX_JEMALLOC` as in the profile protocol,
then run `python/.venv/bin/python notes/architecture/study/compare.py lab14b --reps 5`
from the repository root. The [R](ownership.R) and [Python](ownership.py)
binding probes use the matching archive's R_LIBS, PYTHONPATH and
XTX_EXPECT with four threads. Set `ulimit -c 0` before running.

[All 600 calls](results/branch.tsv) · [Medians and heap profiling](results/branch.medians.tsv) ·
[Ownership trials](results/own-once.tsv) · [Prediction batches](results/factor-screen.tsv)
