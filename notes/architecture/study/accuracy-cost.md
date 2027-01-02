# Cost of prediction and validation checks

Comparisons use XtX at `b191643f` (an earlier explorer build) and `d6d69dda`
(the [numerical checks](../audit/NUMERICS.md#single-vector-predictions)).
Each pair shows **earlier → revised** median milliseconds per call.
This experiment measures changes within XtX. The [follow-up](branch-comparison.md)
reports the later prediction, ownership and explorer measurements.

## Pre-built designs

The three large designs have 100,000 rows and 128 columns. The small
one has 2,048 rows and 16 columns. Mixed means `~ x + b + f`,
interaction means `~ x * f` and continuous means `~ 0 + Z`, with a
numeric matrix Z. The prepared step returns the logistic score and
information. A complete fit uses ordinary products in a penalized Newton
loop starting at zero, including the linear solves and convergence test.

| Design | Operation | R, 1 thread | R, 4 threads | Python, 1 thread | Python, 4 threads |
|---|---|---:|---:|---:|---:|
| Mixed | Prediction | 0.607 → 0.752 | 0.632 → 0.758 | 0.116 → 0.165 | 0.0379 → 0.103 |
| Mixed | Prepared step | 2.03 → 2.04 | 1.09 → 0.619 | 1.91 → 1.98 | 0.54 → 0.666 |
| Mixed | Logistic fit | 14.8 → 15.1 | 12.1 → 12.9 | 8.96 → 8.97 | 4.39 → 5.33 |
| Interaction | Prediction | 0.454 → 0.713 | 0.357 → 0.618 | 0.162 → 0.23 | 0.0487 → 0.0626 |
| Interaction | Prepared step | 2.38 → 2.45 | 1.3 → 1.36 | 2.17 → 2.27 | 1.05 → 0.705 |
| Interaction | Logistic fit | 14.7 → 15.6 | 10.9 → 12.4 | 9.96 → 10.1 | 5.57 → 5.29 |
| Continuous | Prediction | 9.49 → 6.61 | 3.5 → 4.23 | 4.21 → 4.66 | 3.63 → 1.97 |
| Continuous | Prepared step | 61.8 → 60.1 | 17.8 → 17.8 | 59.1 → 58.5 | 16.7 → 16.8 |
| Continuous | Logistic fit | 192 → 182 | 69.2 → 65.7 | 177 → 174 | 67.7 → 60.5 |
| Small continuous | Prediction | 0.0364 → 0.035 | 0.0364 → 0.0326 | 0.0107 → 0.00752 | 0.0107 → 0.00748 |
| Small continuous | Prepared step | 0.135 → 0.133 | 0.119 → 0.119 | 0.0571 → 0.0586 | 0.0415 → 0.0423 |
| Small continuous | Logistic fit | 1.07 → 0.885 | 1.04 → 1.05 | 0.313 → 0.304 | 0.288 → 0.289 |

The large continuous fit improved in all four comparisons. Standalone
factor predictions cost more in every comparison. The largest relative
loss was a four-thread mixed prediction in Python, up by 0.065 ms.
The corresponding full fit took 5.33 ms against 4.39 ms. Four-thread
timings varied substantially between batches, especially for short calls.

For each design, language and thread budget, the [profile harness](../../../website/benchmarks/profile/README.md)
ran four fresh processes in the order earlier, revised, revised, earlier.
The processes used matching CPU affinity and BLAS and XtX thread limits.
Each measured 17 batches per small case and seven otherwise. The
[1,824 batches](results/projection-paired.tsv) give 34 or 14 samples
per version and case. Warm results were also compared elementwise with
one-thread base R on the same data. The maximum scaled difference was
below 1.43 × 10⁻¹³. These timings capture the combined changes to dispatch,
validation and arithmetic, so they cannot isolate the cost of any one check.

## Building and binding in R

[Separate measurements](results/binding-ownership.tsv) with four threads
time construction, the first binding of a compiled sum of predictions,
and a second binding to the same design. The combined column reports
the median of each trial's total. Compilation and evaluation are excluded.

| Design | Build | First bind | Build and first bind | Bind again |
|---|---:|---:|---:|---:|
| Mixed, 100,000 × 128 | 1.06 → 1.11 | 0.429 → 0.359 | 1.49 → 1.47 | 0.046 → 0.044 |
| Mixed, 5 million × 128 | 34.1 → 42.7 | 20.2 → 7.48 | 54.3 → 50.2 | 0.060 → 0.060 |
| Continuous, 100,000 × 128 | 3.49 → 3.49 | 23.9 → 23.8 | 27.3 → 27.3 | 0.061 → 24.4 |

A mixed design takes ownership of its model-frame vectors at construction.
This moves copying earlier and lets the first binding reuse the storage.
A continuous design can borrow Z. A new binding must take its own snapshot,
even when the previous binding used the same R object. Repeated evaluations
of an already bound function do not pay this cost.

The R setup experiment used four fresh processes in the same order,
seed 3911, normally distributed numeric values, a random logical column
and a factor with 126 levels. It excluded one warm-up per layout per process
and ran garbage collection outside each timed trial. Each version has
18 measurements per 100,000-row layout and 10 at five million rows.
