# When base R wins on continuous columns

The [explorer](../../../website/explorer/results.csv) measures a **single matrix term** `~ 0 + Z`. Both methods start with the same numeric matrix in a data frame. For the pre-built comparison, base R already has a dense matrix. Including construction makes base R build a model matrix from the formula. XtX can retain the existing block. The distinction matters if a caller already owns numeric arrays.

## Matched thread budgets at b191643f

The [Performance page](../../../docs/explorer/index.html) uses 73,740 timed batches across 8,832 measurements. All methods ran with the same CPU affinity and thread limits for a given budget. Separate probes checked the live BLAS counts in R, NumPy and SciPy. The largest scaled difference from pre-built base R in the warm-up checks was below 8.70 × 10⁻¹².

These counts show how often the **baseline was faster** on continuous designs. Each mode covers 184 cases. The last column isolates the 58 smallest pre-built cases. A close result counts as much as a large gap.

| Baseline | Threads | Run | Build + Run | Run at 2,048 rows only |
|---|---:|---:|---:|---:|
| Base R | 1 | 89 | 13 | 42 |
| Base R | 4 | 59 | 11 | 41 |
| NumPy | 1 | 107 | 45 | 40 |
| NumPy | 4 | 82 | 26 | 38 |

The [paired experiment](factor-columns.md) compares these changes with the previous XtX implementation. It separates gains from reducing per-call overhead on small continuous designs from the larger gains on factors. For eight responses on continuous columns, XtX won 7 of 32 comparisons with a pre-built matrix and 30 of 32 including construction, pooling both languages and thread budgets.

## Matched thread budgets at 3c79060f

The [previous grid](https://github.com/vincentarelbundock/XtX/blob/19c41576/website/explorer/results.csv) used 73,512 timed batches across 8,832 measurements. All methods ran with the same CPU affinity and thread limits for a given budget. Separate probes checked the live BLAS counts in R, NumPy and SciPy. The largest scaled difference from pre-built base R in the warm-up checks was below 8.70 × 10⁻¹².

These counts show how often the **baseline was faster** on continuous designs. Each mode covers 184 cases. The last column isolates the 58 smallest pre-built cases. A close result counts as much as a large gap.

| Baseline | Threads | Run | Build + Run | Run at 2,048 rows only |
|---|---:|---:|---:|---:|
| Base R | 1 | 89 | 13 | 41 |
| Base R | 4 | 67 | 12 | 45 |
| NumPy | 1 | 106 | 48 | 40 |
| NumPy | 4 | 84 | 29 | 39 |

For a pre-built 100,000 × 128 continuous design, each entry gives the baseline followed by XtX in median milliseconds. Use the [paired timings](#paired-measurements-at-3c79060f) to measure changes between versions. These independent runs compare XtX with other implementations.

| Operation | R, 1 thread | R, 4 threads | Python, 1 thread | Python, 4 threads |
|---|---:|---:|---:|---:|
| One response | 4.55 / 6.44 | 3.86 / 1.89 | 2.16 / 6.37 | 1.66 / 1.92 |
| Eight responses | 9.24 / 9.49 | 5.90 / 4.70 | 9.14 / 9.37 | 2.84 / 4.47 |
| Clustered scores | 35.30 / 50.87 | 35.75 / 15.17 | 14.82 / 50.45 | 15.01 / 14.67 |
| Group variances | 45.18 / 64.67 | 45.37 / 25.38 | 34.19 / 58.58 | 34.71 / 20.23 |
| Centering | 142.52 / 43.18 | 144.84 / 20.54 | 9.56 / 17.80 | 9.60 / 10.10 |
| Sparse conversion | 36.91 / 48.16 | 41.94 / 29.23 | 140.80 / 37.33 | 142.57 / 18.42 |
| Least squares | 40.94 / 42.67 | 17.70 / 14.66 | 38.42 / 43.88 | 15.57 / 18.22 |
| Logistic fit | 288.08 / 185.11 | 176.69 / 58.05 | 216.69 / 172.94 | 100.18 / 57.23 |

On this design, the reductions for clustered scores still cost more than both baselines at one thread. At four threads XtX beats base R and is close to NumPy. NumPy retains an advantage on single responses, and base R still wins many small calls. The full penalized logistic fit favors XtX in all four comparisons.

## Paired measurements at 3c79060f

[Before and after timings](results/columns-paired.tsv) compare the package sources at `df0764c3` and `3c79060f` using the same [profile panels](../../../website/benchmarks/profile/README.md). The pre-built continuous design has 100,000 rows and 128 columns. Values are median milliseconds per call. Each cell gives the previous time followed by the new time.

| Operation | R, 1 thread | R, 4 threads | Python, 1 thread | Python, 4 threads |
|---|---:|---:|---:|---:|
| One response | 11.4 → 6.44 | 3.39 → 2.90 | 10.7 → 6.36 | 3.10 → 1.90 |
| Eight responses | 11.0 → 9.41 | 4.78 → 4.72 | 11.1 → 9.30 | 4.54 → 4.56 |
| Least squares | 49.3 → 42.7 | 15.9 → 14.7 | 50.9 → 43.9 | 18.8 → 18.3 |
| Ridge | 49.3 → 42.7 | 16.0 → 14.7 | 51.1 → 44.2 | 19.0 → 18.0 |
| Clustered scores | 89.4 → 50.9 | 25.5 → 15.1 | 94.2 → 50.4 | 25.5 → 14.4 |
| Group variances | 62.8 → 64.4 | 25.4 → 25.3 | 57.9 → 58.6 | 19.8 → 19.9 |
| Centering | 83.1 → 41.6 | 56.8 → 20.7 | 24.7 → 17.9 | 17.1 → 10.2 |
| Sparse conversion | 114 → 47.3 | 45.6 → 28.2 | 124 → 36.5 | 42.6 → 18.1 |

### What helped

- **Transpose products.** The [row executor](../../../c/src/tiles.c) can read a real response vector directly over each worker's full row range. It retains the compensated product, multiplication residual and wide retry. A computed expression still needs its temporary buffer. The larger span changes where partial sums combine, so roundoff can differ. For multiple responses the [range scan](../../../c/src/structured.c) now expresses a minimum, maximum and finiteness test as a single vectorizable reduction. It preserves the existing bounds and cancellation checks. The eight-response improvement was mostly at one thread.
- **Grouped calculations.** For a dense score, workers read a column directly, with adjacent group sums and corrections. Each group retains row order within a worker. The merge restores the output layout. The ordinary and prepared routes use the same code. In a separate trial, keeping separate double-precision product residuals for each group raised the one-thread sum from 57 to 111 ms. We kept the existing compensated extended-precision addition.
- **Variance.** The [mean pass](../../../c/src/groups.c) can skip exact zero deviations from its first observation. On a mixed design of the same size, one-thread variance fell from 96.3 to 91.0 ms in R and from 65.7 to 59.9 ms in Python. Continuous variance showed no improvement and cost up to 3% more here. A trial removing the loop over consecutive equal codes sped up shuffled groups but slowed sorted groups from 86 to 127 ms. We discarded it.
- **Small calls.** The R binding identifies a matrix term once per transpose call and retains already validated double inputs. At 2,048 × 16 and one thread the score fell from 48.4 to 44.1 µs in R. Python was essentially unchanged at 19 µs. One-thread least squares fell from 122 to 114 µs in R and 64 to 60 µs in Python. Small calls still pay for dispatch, validation and output allocation.
- **Materialization.** [Sparse conversion](../../../c/src/rows.c) can count and write entries directly from matrix columns. The general row iterator still handles scaled combinations and factors. The R sweep writes the result directly, and Python can borrow the input for the duration of the arithmetic. The output owns its values. For a mixed design at four threads, R centering fell from 169 to 23.6 ms. Python stayed near 13.3 ms.

### Method

For each design, language and thread budget we ran the previous, new, new and previous versions in separate processes in that order. The two builds had matching CPU affinity and thread limits. Each process measured five batches at 100,000 rows and 13 at 2,048 rows. The table pools the two processes per version. The TSV also contains one base R reference batch per operation and shape for validation. Those reference batches do not enter the timing comparison. The maximum scaled difference from pre-built base R across this experiment was below 8.70 × 10⁻¹². The Performance page uses an independent grid. Small timing differences can change direction between runs.

## Matched thread budgets at df0764c3

The [previous grid](https://github.com/vincentarelbundock/XtX/blob/aa2bb873/website/explorer/results.csv) compared XtX with base R or NumPy using the same thread budget for both sides. Each row below counts how often the **baseline was faster** out of 184 continuous cases. A small difference counts as much as a large one.

| Baseline | Threads | Run | Build + Run | Run at 2,048 rows only, out of 58 |
|---|---:|---:|---:|---:|
| Base R | 1 | 97 | 23 | 44 |
| Base R | 4 | 71 | 13 | 44 |
| NumPy | 1 | 111 | 63 | 41 |
| NumPy | 4 | 90 | 44 | 42 |

With four threads, all 13 build-inclusive R losses occurred at 2,048 rows. In Python there were also 14 at 20,000 and seven at 100,000. The [harness](../../../website/benchmarks/profile/README.md) runs the formula materializer in both Python methods. The cost difference between the two ways to build a matrix depends on the host.

### Which operations still favor ordinary matrices?

These are **Run** medians in milliseconds at 100,000 rows and 128 continuous columns. Each pair gives the baseline first, then XtX.

| Operation | R, 1 thread | R, 4 threads | Python, 1 thread | Python, 4 threads |
|---|---:|---:|---:|---:|
| One prediction | 5.05 / 8.69 | 3.94 / 2.97 | 2.15 / 4.07 | 1.75 / 3.39 |
| Eight predictions | 10.40 / 9.26 | 5.76 / 3.12 | 12.62 / 7.25 | 6.20 / 2.44 |
| One response | 4.52 / 11.41 | 3.91 / 3.30 | 2.16 / 10.76 | 1.66 / 3.14 |
| Weighted Gram | 84.37 / 46.78 | 48.93 / 12.84 | 67.00 / 48.94 | 24.07 / 13.41 |
| Least squares | 41.15 / 49.39 | 17.42 / 15.87 | 38.42 / 51.12 | 16.58 / 18.97 |
| Logistic fit | 286.17 / 204.93 | 182.11 / 63.57 | 216.90 / 196.08 | 88.96 / 61.68 |

NumPy retains a clear advantage for single vectors on this design. XtX preserves the order of a single prediction and compensates the transpose product. The timings measure the entire call, including validation. They do not isolate a price for accuracy. Multiple prediction columns can share the same matrix multiply. The full logistic fit also benefits from repeatedly using the weighted Gram kernel.

Each process was pinned to one or four physical cores. Separate probes verified the XtX settings and the live OpenBLAS counts for R, NumPy and SciPy at both budgets. The [runner](../../../website/benchmarks/profile/run.py) lets idle workers yield to other pools after preliminary Python timings showed stalls near 6 ms. We applied the same settings to every method. The two budgets cover 73,272 timed batches. The largest scaled difference from the corresponding pre-built base R result was below 8.70 × 10⁻¹².

## Dense predictions and small calls at df0764c3

A matrix term already has the columns in formula order. The old multi-column prediction copied them into a temporary panel for every block of 2,048 rows. [The shared kernel](../../../c/src/contract.c) now reads the input and coefficients directly, using the same block boundaries and BLAS multiply. Other formulas still get the general treatment. Single-vector prediction keeps its existing addition order, including under cancellation.

These are paired **Run** measurements for eight predictions, in milliseconds. Each cell reports the two process medians for one version on the same inputs.

| Rows × columns | R before | R after | Python before | Python after |
|---|---:|---:|---:|---:|
| 2,048 × 16 | 0.109, 0.108 | 0.067, 0.066 | 0.0148, 0.0149 | 0.0101, 0.0102 |
| 2,048 × 128 | 0.569, 0.569 | 0.177, 0.175 | 0.102, 0.097 | 0.036, 0.036 |
| 20,000 × 128 | 1.72, 2.19 | 0.717, 0.703 | 0.707, 0.697 | 0.441, 0.468 |
| 100,000 × 128 | 5.50, 5.49 | 2.91, 2.92 | 3.17, 3.27 | 2.46, 2.43 |

**Small R calls.** At 100 × 16, `crossprod(X, y)` took about 42 µs in a separate diagnostic on the old build. Reconstructing argument names alone took about 7 µs. Those timings used four XtX workers and one BLAS thread. The [R method](../../../r/R/algebra.R) now skips that work for ordinary positional calls. Named arguments and forwarded dots still get the full checks. At 2,048 × 16, the paired process medians fell from 59 and 57 µs to 41 and 46 µs. Base R took 8 µs. Dispatch, design checks and the numerical kernel still cost more than a small dense product.

**Measurement.** The [paired batches](results/prediction-paired.tsv) used the [profile inputs and panels](../../../website/benchmarks/profile/README.md) in pre-built mode. For each language and shape we ran the package code at `20b90e4b`, `df0764c3`, `df0764c3` and `20b90e4b` in separate processes, with four cores and matching XtX and BLAS limits. Each process measured 13 batches at 2,048 rows and five elsewhere. Every eight-prediction output matched base R exactly on these inputs. Across all four operations the largest scaled error was below 4.13 × 10⁻¹³. These measurements cover a single machine and one kind of formula.

## Explorer results at 20b90e4b

This [earlier grid](https://github.com/vincentarelbundock/XtX/blob/75a17526/website/explorer/results.csv) used four XtX workers and one BLAS thread. The current explorer matches the thread budgets across methods, so use the paired measurements above to isolate code changes.

Base R had the lower median in **71 of 184** pre-built continuous cases and **14 of 184** including construction. In the earlier grid those counts were 102 and 18. The two grids are separate runs on the same machine. Small margins can change sign between runs. The [paired measurements](#paired-measurements-at-20b90e4b) below help distinguish changes in the implementation from changes in timing.

| Rows | Pre-built, 16 cols | Pre-built, 128 cols | Build, 16 cols | Build, 128 cols |
|---:|---:|---:|---:|---:|
| 2,048 | 27 | 16 | 13 | 1 |
| 20,000 | 11 | 7 | 0 | 0 |
| 100,000 | 4 | 6 | 0 | 0 |
| 1,000,000 | 0 | 0 | 0 | 0 |

Each cell counts operations for which base R was faster. The first three sizes each cover 29 operations. The million-row comparison covers only weighted Gram, eight responses, group sums and joint or separate Gram and score. At one million rows and 128 columns, the eight-response call in R took 47.6 ms with XtX and 53.1 ms with base R.

At 100,000 rows, base R won eight predictions, group counts and both conversions at both widths. At 128 columns it also won one prediction and centering. The latter took 179 ms with XtX versus 144 ms with base R, reversing the ordering in the shorter paired run. The complete pre-built logistic fit at this size took 62.8 ms in XtX R and 176.0 ms in base R. Ridge took 16.0 and 17.1 ms respectively.

NumPy had the lower median in **81 of 184** pre-built continuous cases and **32 of 184** including construction. At 100,000 × 128, Python group sums took 1.73 ms with XtX and 12.59 ms with NumPy. Least squares took 41.83 and 38.67 ms respectively. A faster score still leaves the Gram and solve to pay for.

## Paired measurements at 20b90e4b

The [raw batches](results/continuous-paired.tsv) compare the package sources at `9240ac35` and `20b90e4b`, verified against both source manifests. The [explorer harness](../../../website/benchmarks/profile/README.md) generated the inputs and timed pre-built calls. A base R process supplied reference values. For each language we ran the old, new, new and old builds in separate processes in that order. Each process measured five batches per operation, or 13 at 2,048 rows. Every output agreed with base R to a maximum scaled difference below 4.13 × 10⁻¹³. We used four XtX workers and one BLAS thread on one machine.

Each pair below gives both process medians in milliseconds for 100,000 rows and 128 columns. The base R column applies to R. For Python comparisons with NumPy use the explorer.

| Operation | Base R | Earlier XtX R | Revised XtX R | Earlier XtX Python | Revised XtX Python |
|---|---:|---:|---:|---:|---:|
| One response | 3.85 | 6.07, 6.04 | 6.23, 3.42 | 4.99, 5.27 | 3.02, 3.02 |
| Gram | 12.82 | 12.63, 12.71 | 12.69, 12.73 | 37.91, 38.05 | 38.07, 38.05 |
| Least squares | 16.78 | 18.73, 18.95 | 16.10, 16.03 | 43.82, 43.90 | 41.73, 41.61 |
| Ridge | 16.70 | 18.97, 18.73 | 16.02, 16.14 | 43.76, 43.81 | 41.65, 41.80 |
| Logistic step | 58.13 | 19.69, 18.98 | 16.49, 16.58 | 18.87, 18.60 | 16.07, 16.08 |
| Group sums | 6.58 | 7.06, 6.86 | 1.96, 1.94 | 27.89, 13.00 | 1.75, 1.74 |
| Group means | 6.58 | 7.26, 7.51 | 2.02, 2.13 | 26.36, 13.79 | 1.83, 1.84 |
| Center | 165.15 | 99.99, 130.43 | 95.78, 95.07 | 19.90, 27.63 | 17.21, 17.32 |
| Dense conversion | 0.0012 | 11.83, 15.31 | 12.58, 17.02 | 8.01, 8.43 | 7.03, 6.98 |

### What changed and where it helps

* **One response.** The executor used to reserve 64 rows for each of 128 possible instructions. It now divides the same 64 KiB of scratch among the instructions in the program. For this single input, the design panel budget limits the block to 508 rows. Workers split the observations independently of this block size. Eligible dense scores use four lanes with [compensated multiplication and addition](../audit/NUMERICS.md). Either change alone disappointed in trial builds. With fixed blocks the Python score slowed from about 5.1 to 6.7 ms. With just larger blocks the R score took 6.22 ms against 6.02 ms before. We discarded two other slower implementations.
* **Variation matters.** In the first revised R process, the five one-response batches went from 7.87 to 8.65, 6.23, 4.16 and 3.21 ms. The two process medians fall on opposite sides of base R. The least-squares and ridge timings improved in both processes. The unchanged Gram still accounts for most of those fits, especially in Python.
* **Group sums and means.** One numeric matrix term is already in formula order. The bindings can read it directly and divide independent columns among workers. R counts local levels with `tabulate()` after validating the codes. These unweighted sums now use the same order as a dense design in each language. R can combine partial sums and Python follows `np.add.at` row order. Changing grouping order can affect rounding. Weighted grouped scores retain their compensated reduction.
* **Materialization.** Centering in R postpones labeling until after the arithmetic. R still has to construct and label a public dense output. Base R can return the matrix it already owns. Python borrows the numeric block internally and copies the public array. This helped on the wide case but hurt conversion at 20,000 × 16, where the old Python medians were about 0.016 ms and the new ones 0.046 ms.
* **Small fits.** The original gap persists at 2,048 × 16. Least squares in R fell from about 0.126 to 0.117 ms against 0.041 ms in base R. At 20,000 × 16 it fell from about 0.45 to 0.35 ms against 0.34 ms. Users starting with a dense matrix and making only a few small products should include object creation and dispatch costs in their decision.

## Earlier grid at bba7ae1d

Each entry counts operations where the base R median was lower in the [earlier CSV](https://github.com/vincentarelbundock/XtX/blob/9bed5298/website/explorer/results.csv). Ties and the size of each win carry no weight. The first three sizes have 29 operations each and the largest size has five. These are single-machine observations with four XtX workers and one BLAS thread requested. A small difference in medians does not establish a repeatable difference.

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

### What remained at 9240ac35

- **One response, least squares and ridge.** All six pre-built cases for each of these operations favored base R. The single response uses compensated accumulation in the row executor. On the new 100,000 × 128 run it took 7.23–7.27 ms in R versus 4.28 ms for base R. The ordinary Gram took 18.16–18.54 ms versus 20.71 ms. Least squares and ridge also compute the response product and solve a system. Both fits still cost about 31 ms versus 18–19 ms for base R. These timings do not isolate all costs of a fit.
- **Dense output, centering and sparse conversion.** Base R can return the input from `as.matrix()`. XtX materializes 102.4 MB at 100,000 × 128. Centering expands the design before column operations. Conversion to sparse storage counts and emits nearly every entry for this fixture. Timing ranges overlap for centering and sparse conversion on this wide case.
- **Grouped work.** The R grouped sums shortcut still checks the explicit dense path. A formula can therefore rebuild numeric blocks for this operation. For means, the benchmark precomputes group sizes for base R while XtX computes counts in the statistic. Group counts alone are mostly a comparison with `tabulate()`. The new variance kernel can borrow the matrix and distribute columns across workers.
- **Small problems.** One confirmation process timed six successive 2,048 × 16 weighted Gram batches near 6 ms after three near 0.18 ms. The same revision in two independent four-worker processes gave medians of 0.19 and 0.18 ms across 13 batches each. The single-response call took about 0.06 ms versus 0.008 ms for base R. Fixed call costs matter, but the source of the 6 ms episodes remains unresolved. All original batches remain in the CSV.

For a concrete counterexample to a general dense slowdown, the complete pre-built logistic fit on 100,000 × 128 took 101 ms in XtX R and 239 ms in base R on the earlier grid. This result includes convergence. It does not predict other dimensions or models.
