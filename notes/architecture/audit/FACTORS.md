# Compensated products for factors

See [the newer intercept measurements](MARGINS.md) for subsequent
changes to the same factor workloads.

**Keep the change.** All eight warm factor comparisons improved by
13–25% over the previous draft. The largest complete fit changed by
about 1%. On that fit the previous draft spent about 33 ms on setup and
the revised draft still does. Accelerating a single kind of product
only changes part of each evaluation, and a line search can skip the Gram
entirely.

## Complete logistic fits

Four threads, R, one continuous predictor and a 100-level factor. Times
are in milliseconds and include objective setup, rejected trials and
convergence. They start with an existing design.

| Rows | Main | Previous draft | Revised draft |
| ---: | ---: | ---: | ---: |
| 200,000 | 43.19 | 23.45 | 23.06 |
| 5,000,000 | 449.44 | 466.89 | 462.23 |
| Setup alone at 5M | 21.03 | 33.23 | 33.14 |

The [raw fits](factor-fits.tsv) contain two batches in opposite build
order. The table pools the 34 measured fits for each build and size,
excluding iteration zero in each batch. At 5M the two revised medians
were 463.13 and 461.73 ms. The previous draft took 464.69 and 466.94 ms.
The small differences warrant caution. The three builds agreed on six
steps and two rejections at 200k, five steps and two rejections at 5M,
and 15 and 13 evaluations respectively. Maximum absolute coefficient
difference from main was below `4e-16`.

## Warm logistic score and Hessian

Each call includes prediction, probabilities, weights, score and Gram.
Preparation, objective evaluation and the solver are outside this timing.
Speed changes compare the two drafts. All timings are medians in ms.

| Host | Rows | Factors | Main | Previous | Revised | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R | 200k | 1 | 0.889 | 0.912 | 0.762 | 16% |
| R | 200k | 2 | 1.062 | 1.585 | 1.197 | 24% |
| R | 5M | 1 | 12.14 | 22.74 | 19.58 | 14% |
| R | 5M | 2 | 15.12 | 35.49 | 28.71 | 19% |
| Python | 200k | 1 | 0.391 | 0.893 | 0.735 | 18% |
| Python | 200k | 2 | 0.522 | 1.420 | 1.070 | 25% |
| Python | 5M | 1 | 8.96 | 21.67 | 18.92 | 13% |
| Python | 5M | 2 | 11.97 | 33.26 | 26.68 | 20% |

The revised draft is inside 1.25 times main for the two 200k R cases.
The other six remain outside that target. The [raw steps](factor-steps.tsv)
include peak process memory. On 5M with two factors R used about 477 MiB
on both drafts. Python used about 367 and 365 MiB. The largest scaled
discrepancy in this timing harness was below `3.08e-14`. The separate
exact tests below are more informative about catastrophic cancellation.

## What changed

The profile pointed to repeatedly loading and storing two extended
numbers at a factor index. In the [C executor](../../../c/src/tiles.c),
an indexed product with one numeric operand besides the weight can now
use two parallel double sums. Fused multiply-add recovers the part lost
when the product is rounded. One sum receives the rounded product and
the second receives that residual. Both sums keep their own addition
correction. The four doubles occupy the space of the previous two
extended values. Each worker keeps both parts separate until the final
merge. The public API and the compiled instructions are unchanged.

This path currently targets GCC 8 or newer on glibc x86-64 with hardware
FMA and the expected floating-point layout. GCC generates the baseline
row loop as well. Other configurations keep wide arithmetic for these
products. There is no global fast-math option. Products of three numeric
values, including a continuous predictor squared times a weight, keep
the wide multiplication.

The first experiment with a shared correction lost the unit between
opposite large products. Splitting the two sums fixed that case within
one worker. Combining the two parts before merging workers brought the
failure back. A later trial allowed just one worker to switch precision
and produced a large spurious residual. Every worker now retries the
affected output in wide precision together. Other outputs keep their
original accumulators.

A second-order error in an addition correction can itself swallow a
small term. The screen uses the interval from `n * DBL_EPSILON` to
its reciprocal for nonzero magnitudes. The ratio of these endpoints
reflects the scale of second-order accumulation errors. An out-of-range
weight or indexed product, including a product that lost range, triggers
the wide retry. This is a conservative screening rule. Rescaling data
can trigger an extra pass, and it gives no universal relative error bound.

## Numerical evidence

- The [R](../../../r/inst/tinytest/test_reduction_selection.R) and
  [Python](../../../python/tests/test_accuracy.py) tests cover the unit
  in `1e40 + 1e16 + 1 - 1e16 - 1e40` on this build, and the residual
  `-2^-54` in a signed product. They include 131,072 rows with opposite
  products on different workers. A further case puts the only small
  input on the first worker. Rounding only its products would introduce
  a residual of magnitude `2^-71` in a result that must be `2^-42`.
- [factor-residual.R](factor-residual.R) checks 32 levels with 2,048
  pairs per level. The exact answer is `2048 * ((1+h)*(1-h)-1)`.
  With `h = 2^-27` both drafts recovered the residual at every level.
  With `h = 2^-35` the revised path returned exactly `-2^-59` at
  all 32 levels with one and four requested threads. The previous
  draft and the build with the optimization disabled returned zero.
  This stronger result is specific to the accelerated path.
- On this host 1,320 focused R checks also passed with the accelerated
  path compiled out, and separately with undefined-behavior sanitization
  of the changed C file. The fallback run used the same machine.
  [Independent rational references](oracle.py), [estimator checks](../validation/README.md)
  and the [XtX.fit rehearsal](../downstream/README.md) passed. Other
  floating-point layouts and broader guarantees remain open in
  [issue #43](https://github.com/vincentarelbundock/XtX/issues/43).

The final full suites recorded 28,984 R checks with zero failures and
4,807 Python passes, 344 skips and 83 warnings. Core synchronization
passed. The implementation adds 120 maintained C lines, excluding
generated copies. The branch retains 4,194 fewer maintained lines than
the comparison build of main.

## Reproduction

Main was `4f94fb5e`, the previous draft `2fc658c3` and the revised
production code `347f2518`. Use the [same machine and harness as the
previous comparison](CONTRACT.md#reproduce), four XtX and BLAS threads,
CPUs 0, 2, 4 and 6, and one process at a time. For each warm case run
main once, then previous, revised, revised and previous in fresh processes.
Pool the raw calls across both runs of each draft, using 51 repetitions
per process at 200k and 21 at 5M. For [fit.R](../fit.R) run main,
previous and revised, then reverse the order. Run
`Rscript notes/architecture/audit/factor-residual.R` for each installation
separately. No database code changed in this comparison.
