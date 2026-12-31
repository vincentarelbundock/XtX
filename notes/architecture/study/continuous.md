# When base R wins on continuous columns

The [explorer](../../../website/explorer/results.csv) measures a **single matrix term** `~ 0 + Z`. Both methods start with the same numeric matrix in a data frame. For the pre-built comparison, base R already has a dense matrix. Including construction makes base R build a model matrix from the formula. XtX can retain the existing block. The distinction matters if a caller already owns numeric arrays.

## Published grid at bba7ae1d

Each entry counts operations where the base R median was lower. Ties and the size of each win carry no weight. The first three sizes have 29 operations each and the largest size has five. These are single-machine observations with four XtX workers and one BLAS thread requested. A small difference in medians does not establish a repeatable difference.

| Rows | Pre-built, 16 cols | Pre-built, 128 cols | Build, 16 cols | Build, 128 cols |
|---:|---:|---:|---:|---:|
| 2,048 | 29 | 21 | 14 | 4 |
| 20,000 | 15 | 13 | 0 | 0 |
| 100,000 | 11 | 10 | 0 | 0 |
| 1,000,000 | 1 | 2 | 0 | 0 |

Base R won **102 of 184** pre-built comparisons and **18 of 184** with construction. Of those 102 pre-built losses, 50 were at 2,048 rows. The examples below separate conclusions from the grid, the code and follow-up measurements. The grid remains a record of one revision. Later timings below use independent runs.

### Eight responses exposed a regression

In the grid, base R won every pre-built `crossprod(X, Y)` with eight responses. The earlier numeric formula route used packed multiplication. Sending the same continuous matrix term through the shared executor fixed the weighted Gram but added expensive screening to the rectangular product. At one million rows and 128 columns, pre-built XtX R weighted Gram fell from 3,411 ms in [the earlier grid](https://github.com/vincentarelbundock/XtX/blob/28ac9b91/website/explorer/results.csv) to 184 ms. The eight-response product went from 35.7 to 253.3 ms.

We instrumented an R build of `98d9edfb` with a monotonic clock around each part of the unweighted rectangle in [tiles.c](../../../c/src/tiles.c). The [stage records](results/continuous-stages.tsv) count calls from zero. Excluding the first call, the medians in milliseconds were

| Rows × columns | Range checks | Matrix multiply | Column norms | Screen and replay | Entries replayed |
|---|---:|---:|---:|---:|---:|
| 100,000 × 16 | 0.78 | 1.20 | 2.86 | <0.01 | 0 |
| 100,000 × 128 | 6.97 | 6.96 | 16.08 | <0.01 | 0 |
| 1,000,000 × 128 | 46.91 | 30.93 | 161.64 | <0.01 | 0 |

The serial sum of squares in extended precision read both operands again. The new screen in `9240ac35` uses the maximum absolute entry of each column from the range check. The Euclidean norm is at most that maximum times the square root of the row count. This bound can send **more** cells to compensated replay, particularly with outliers. The bound cannot mathematically exclude a cell flagged by the exact norm test. Workers validate separate columns. The symmetric product still gets its norms from its diagonal, with a separate check for underflow.

[Follow-up timings](results/continuous-cross.tsv) use the [same generator and panels](../../../website/benchmarks/profile/README.md), pre-built mode, 128 columns, five batches per process. A base R process supplied reference values. Each XtX binding ran in old, new, new, old order. These are the two process medians per revision in milliseconds. All outputs passed the elementwise check.

| Rows | Binding | 98d9edfb | 9240ac35 | Base R |
|---:|---|---:|---:|---:|
| 100,000 | R | 30.58, 30.51 | 4.82, 4.78 | 5.32 |
| 1,000,000 | R | 239.70, 239.86 | 57.60, 47.94 | 54.06 |
| 100,000 | Python | 33.39, 33.38 | 9.51, 10.02 | 5.32 |
| 1,000,000 | Python | 293.63, 294.38 | 105.86, 105.66 | 54.06 |

The million-row R results straddle base R. They still exceed the earlier formula path without the shared cancellation screen. Both bindings test exact recovery of a residual of one between two contributions of opposite sign and magnitude 10²⁰.

### What remains

- **One response, least squares and ridge.** All six pre-built cases for each of these operations favored base R. The single response uses compensated accumulation in the row executor. On the new 100,000 × 128 run it took 7.23–7.27 ms in R versus 4.28 ms for base R. The ordinary Gram took 18.16–18.54 ms versus 20.71 ms. Least squares and ridge also compute the response product and solve a system. Both fits still cost about 31 ms versus 18–19 ms for base R. These timings do not isolate all costs of a fit.
- **Dense output, centering and sparse conversion.** Base R can return the input from `as.matrix()`. XtX materializes 102.4 MB at 100,000 × 128. Centering expands the design before column operations. Conversion to sparse storage counts and emits nearly every entry for this fixture. Timing ranges overlap for centering and sparse conversion on this wide case.
- **Grouped work.** The R grouped sums shortcut still checks the explicit dense path. A formula can therefore rebuild numeric blocks for this operation. For means, the benchmark precomputes group sizes for base R while XtX computes counts in the statistic. Group counts alone are mostly a comparison with `tabulate()`. The new variance kernel can borrow the matrix and distribute columns across workers.
- **Small problems.** One confirmation process timed six successive 2,048 × 16 weighted Gram batches near 6 ms after three near 0.18 ms. The same revision in two independent four-worker processes gave medians of 0.19 and 0.18 ms across 13 batches each. The single-response call took about 0.06 ms versus 0.008 ms for base R. Fixed call costs matter, but the source of the 6 ms episodes remains unresolved. All original batches remain in the CSV.

For a concrete counterexample to a general dense slowdown, the complete pre-built logistic fit on 100,000 × 128 took 101 ms in XtX R and 239 ms in base R on the published grid. This result includes convergence. It does not predict other dimensions or models.
