# When to take a snapshot

**Bind once when only the coefficients change.** A local evaluator
keeps the values it needs for its lifetime. Repeated evaluations reuse
those values. If several compiled functions must see the same
borrowed matrix, call `design_own(X)` once and bind each to that snapshot.
Take a new snapshot when the calculations should see changed values.

## Binding costs

Four XtX threads, 128 columns, nine warm trials per case. Times are
medians in milliseconds on `0c6a32c8`. The [full table](results/ownership.tsv)
also includes the pre-metadata baseline `3d540ce7`. The source bind
prepares a sum of predictions. The next two binds use the same snapshot
for that sum and a sum of squared predictions.

| Language | Source | Bind source | Own once | Bind sum | Bind squares | Own and bind both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R | Matrix 100k | 22.712 | 22.526 | 0.1423 | 0.0401 | 22.709 |
| R | Mixed 100k | 0.2675 | 0.0885 | 0.0529 | 0.0375 | 0.1790 |
| R | Mixed 5M | 0.2740 | 0.0883 | 0.0534 | 0.0358 | 0.1775 |
| Python | Matrix 100k | 9.594 | 8.913 | 0.0372 | 0.0085 | 8.958 |
| Python | Mixed 100k | 0.0850 | 0.0440 | 0.0088 | 0.0065 | 0.0593 |
| Python | Mixed 5M | 0.0787 | 0.0416 | 0.0086 | 0.0072 | 0.0567 |

- **Matrix** starts from a borrowed 100,000 × 128 double matrix
  (102.4 MB). R uses `~ 0 + Z`, Python uses `XtX.from_array()` on a
  column-major array. A direct bind must capture and validate the matrix
  again each time. An explicit snapshot pays that cost once. Each bound
  function keeps the private data alive even after the caller drops the
  snapshot handle.
- **Mixed** uses `~ x + b + f` with a numeric column, a logical column
  and a 126-level factor. The design already owns its values. Binding can
  share the validated buffers. The similar times at 100k and 5M rows
  exclude construction and the first validation of those buffers.

The change has costs. At 5M rows the first R bind to a snapshot rose
from 0.041 to 0.053 ms. In Python taking the snapshot rose from 0.019
to 0.042 ms while binding the source fell from 0.111 to 0.079 ms. On
the borrowed matrix, direct binding rose from 22.31 to 22.71 ms in R
and from 9.17 to 9.59 ms in Python. The dominant cost of capturing
borrowed values remains.

## What the timers include

The [R](../study/ownership.R) and [Python](../study/ownership.py)
drivers at `8512ac83` compile a sum of predictions and a sum of squared
predictions. Each driver warms the source bind and discards a trial that
checks equality of the two total evaluators and a finite sum of squares.
Each timed trial then runs these steps in order after garbage collection.

1. Bind the total directly to the existing design.
2. Create a fresh `design_own()` snapshot of that design.
3. Bind the total to the snapshot.
4. Bind the squares to the same snapshot.

The last table column sums steps 2–4 within each trial before taking
the median. The TSV also reports steps 2–3 together and selected trial
ranges. All handles survive until the trial ends. Only the first step
immediately follows garbage collection. The second function was never
timed on the source directly.

Fixed order and a single process per language and revision limit
comparisons of small differences. For example, R source binds of the
borrowed matrix ranged from 22.26 to 24.00 ms on the candidate alone.

Data generation, design construction, compilation, evaluation and
cleanup are outside the timers. No groups or fixed inputs were passed.
These probes measure binding latency. See [complete fits](FITS.md)
for construction and evaluation, and the [R](../../../r/inst/tinytest/test_binding_lifetime.R)
and [Python](../../../python/tests/test_binding_lifetime.py) cases for
storage and dependency checks.
