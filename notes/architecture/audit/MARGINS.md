# Computing intercept products from factor levels

**Both complete R fits took less time than main in this comparison.**
The 5M fit improved by 8.7% against the previous draft and 4.3% against
main. Six of eight warm steps still exceed 1.25 times main. This
comparison covers the in-memory executor on one machine.

## Complete logistic fits

Four threads, a continuous predictor and a 100-level factor. Times
are medians in milliseconds for 34 fits per build, starting from an
existing design and including setup, line searches and convergence.

| Rows | Main | Previous draft | Revised draft |
| ---: | ---: | ---: | ---: |
| 200,000 | 51.71 | 24.80 | 23.14 |
| 5,000,000 | 489.27 | 512.42 | 468.09 |
| Setup alone at 5M | 32.33 | 53.50 | 50.92 |

The [raw fits](margin-fits.tsv) include two batches in opposite build
orders. At 5M the revised medians were 476.45 and 464.19 ms. Main took
489.29 and 487.92 ms respectively. Absolute times changed between
experiments, including setup on main. Compare builds within this run.
The entire gain at 5M is small enough to merit replication on another
machine.

All builds took six steps at 200k and five at 5M, rejected two trials at
each size and made 15 and 13 calls respectively. Coefficients differed
from main by less than `4e-16` in absolute value.

## Warm score and Hessian

Each call includes prediction, probabilities, weights, score and weighted
Gram. It excludes binding, objective evaluation and solving. These are
medians in milliseconds from the [raw calls](margin-steps.tsv).

| Host | Rows | Factors | Main | Previous | Revised | Revised / main |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 200k | 1 | 0.903 | 0.767 | 0.623 | 0.69 |
| R | 200k | 2 | 1.085 | 1.220 | 1.033 | 0.95 |
| R | 5M | 1 | 11.90 | 19.50 | 15.14 | 1.27 |
| R | 5M | 2 | 18.89 | 31.08 | 25.84 | 1.37 |
| Python | 200k | 1 | 0.397 | 0.732 | 0.572 | 1.44 |
| Python | 200k | 2 | 0.512 | 1.066 | 0.870 | 1.70 |
| Python | 5M | 1 | 9.12 | 18.90 | 14.52 | 1.59 |
| Python | 5M | 2 | 13.77 | 27.50 | 22.24 | 1.61 |

Every case took 15–23% less time than the previous draft. Maximum
scaled discrepancy in the warm harness was below `3.08e-14`. The
complete fit uses stable tail arithmetic and requests the Hessian only
at accepted points. The warm harness always requests it. No complete
Python fit is included in these timings.

## Why there is less work

Every row belongs to one factor level, including the reference level.
For example, adding up the weighted sums of a numeric column by level
gives its product with the intercept. The [row executor](../../../c/src/tiles.c)
uses the intercept's space to accumulate the reference level. It
recovers the intercept when combining the workers, before rounding the
individual levels to doubles. This works for scores, symmetric products
and either or both sides of rectangular products. Prediction keeps the
original coefficient order. No model-specific instruction is needed.

This requires a leading intercept and a factor with the first level
omitted. Merging a large table of level totals can take longer than a
row scan. A preliminary trial with 50,000 rows and factors of 500 and 300
levels went from 7.7 to 9.5 ms. The executor now uses a conservative
estimate for each design. Levels times design width times requested
workers must fit within the row count. The choice is independent of
other requested outputs. The estimate can overstate the work for one
large factor and does not predict every rectangular product's cost.

An earlier trial changed the arithmetic of all numeric columns. One
small product forced a repeat of a whole score calculation. That version
made the large fit slower and was discarded.

## Numerical limits and safeguards

- An early version gave zero for the intercept with weights
  `(1e40, 1, -1e40, 1e20, -1e20)` and levels `(a, b, c, a, c)`.
  The correct sum is one. Switching to wider precision while keeping
  the level order still lost the unit. A range retry now also restores
  the original row order for that output on every worker.
- The same problem can arise with unit weights and the extreme values
  in a numeric column. The fallback implementation lacks the product
  range screen. It retains the original layout. The optimization is
  currently limited to the [paired accumulator](FACTORS.md) on supported
  GCC and glibc x86-64 builds with FMA. An additional factor index
  changes where that accumulator stores a product, without changing how
  it retains multiplication errors.
- The [R](../../../r/inst/tinytest/test_reduction_selection.R) and
  [Python](../../../python/tests/test_prepared.py) tests also check the
  exact remainder `2^-34` between opposite `2^20` contributions, both
  rectangular orientations, and outputs sharing a design when just
  some results retry. Separately, 49 pairs of designs at one and four
  threads matched dense integer references for both ordinary and
  rescaled inputs. The R checks were repeated with paired products
  disabled and with undefined-behavior sanitization of the changed C file.
- The [independent arithmetic checks](oracle.py) reported a worst
  scaled error below `1.02e-15` for the rational fixtures. The screens
  cannot guarantee a correct last bit for every input. Further
  portability checks remain open in [issue #43](https://github.com/vincentarelbundock/XtX/issues/43).

## Validation

The final R run reported 29,012 checks in 160 files with zero failures.
The Python suite reported 4,808 passes, 344 skips, 83 warnings and one
failure. At `OMP_NUM_THREADS=2`, the default-thread test expects two
threads when the caller supplies three as the limit. The core caps
three at two before halving, giving one. This reproduced on the previous
draft and is tracked in Kata as `xtx#n21y`. With `OMP_NUM_THREADS=4`
all 98 options, preparation and accuracy tests passed. No thread
setting or test expectation was changed.

The [complete estimator checks](../validation/README.md) passed in memory
and on DuckDB in R and Python. The [XtX.fit rehearsal](../downstream/README.md)
passed on a disposable copy. Core synchronization passed.

## Reproduction

Use the [previous harness and run order](FACTORS.md#reproduction) with
main `4f94fb5e`, previous draft `849986d9` and revised `947fa3f4`.
The subsequent guard in `55a3bd29` disables the optimization on builds
without paired products. Timings are for the accelerated build, prior
to that guard. Pool both draft runs for the warm steps, and exclude
iteration zero in each batch of fits. The maintained C source grew
by 57 lines across both commits. The branch has 4,137 fewer maintained
lines than the main comparison build.
