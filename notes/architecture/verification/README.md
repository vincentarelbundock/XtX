# Architecture freeze assessment

**Keep PR #41 in draft.** The new implementation shares more arithmetic,
removes the old capture machinery and improves the hardest fit in this
sample. The measurements also show real losses. The
[validation run](results/validation/README.md) passed every correctness check
and confirmed mixed speed. A [local follow-up](results/threading/README.md)
tests how the BLAS thread limit affects Python fits. The
[freeze](CLOSEOUT.md) ends here. The items at the end of this page are backlog.

## Run on the validation machine

Use a fresh, full Git checkout of `experiment/architecture` on Linux. Run
from the repository root. The script pins the production code to
`ccaad2db` and main to `4f94fb5e`. It builds isolated packages from
`git archive` without switching branches. Keep the machine idle.

```bash
ulimit -c 0
bash notes/architecture/verification/compare.sh
```

* Install the R build and test dependencies from [DESCRIPTION](../../../r/DESCRIPTION),
  including tinytest, DBI, Matrix and DuckDB, plus microbenchmark. For the
  Python dependencies use `make py-install` with uv in a fresh checkout.
  The runner uses `python/.venv/bin/python`, Meson, Ninja, an OpenMP C
  compiler, Make, taskset, lscpu and jemalloc with thread counters.
* Set `XTX_BENCH_CPUS` to four available CPU IDs on separate physical
  cores if `0,2,4,6` is unsuitable. Set `XTX_JEMALLOC` to the shared library
  path if `libjemalloc.so.2` is unavailable. Only allocation workers load
  jemalloc. `XTX_TEST_WORKERS` defaults to three.
* The default runs full R and Python suites, R package check, independent
  numerical checks at one and four threads, then serial comparisons.
  Append `tests` or `bench` to run just that phase in a fresh checkout.
  Existing study directories are protected against overwrite. Server
  containers, compiler variants, GSL, fuzzing and sanitizers are separate
  checks. The [complete run](results/validation/README.md) took 17 minutes
  on the larger machine.

Keep `.arch/study/closeout/` with the revisions and logs. Check the
following before lifting the hold.

1. Require the final suites and package check to pass. Account for skips.
   Check the numerical tables in `checks/`, including convergence.
2. In `products.tsv`, compare `score3` across main, the original freeze
   and the candidate. Check both process orders. Inspect full scores,
   predictions and quadratic diagonals as well.
3. Inspect `comparison-*.medians.tsv` for ordinary operations, full fits,
   accuracy, peak resident memory and separate heap counts. Compare
   `factor-fits-*.medians.tsv` at 200,000 and five million rows, one and
   two factors, R and Python, one and four threads. Total time includes
   construction, binding, line searches and convergence. Report losses
   alongside gains. Compare ordinary with ordinary, and prepared with
   main's block. For XtX scaling, compare `t1` with `t4` ending in
   `-blas1` (one BLAS thread requested in both). Compare the two `t4`
   runs to see the effect of requesting four BLAS threads instead.
   The fit harness checks coefficients and trajectories within each run.
4. Use `selection.tsv` to check selected Gram and SQL projection memory
   against the earlier architecture revision `694750c2`. This is a
   separate comparison from main. Investigate changes in peak resident
   memory together with the host allocation counters.

## What was checked here

| Revision | Scope | Result |
|---|---|---|
| `ccaad2db` | New selected-score cases | 86 R checks and 10 Python tests passed |
| `ccaad2db` | Python extension with ASan and UBSan | 404 passed, 2 skipped, 8 deselected |
| `ccaad2db` | Full R and Python suites and R package check | [Passed on the larger machine](results/validation/README.md) |
| Before the score change | Full local suites | R 33,150 checks in 196 files, Python 5,187 passed and 344 skipped |
| Before the score change | R CMD check --no-manual | OK, incoming checks disabled and missing suggested packages allowed |
| Before the score change | Database checks including PostgreSQL 16, MySQL 8 and MariaDB 10.11 | R 807 checks passed, Python 510 passed and 121 skipped |
| Before the score change | Compiler fuzzer with sanitizers | 5 million graphs, 311,846 mutations accepted and 4,688,154 rejected |

The local and database runs overlap. Some skips require external engines,
locales or server features. The earlier full Python run used `ce3f8e43`.
The full R rerun used `dc9cabe7` after correcting two reference
expectations for retained SQL levels and representable products with
overflowing intermediates. No website changes are included in this review.

### Accuracy

The kernels of products changed after this assessment. `split.c` checks the
bounds of split sums against exact ones. `extremes.py SEED REPS` and
`extremes-formula.py SEED REPS` compare products with fractions, and
`extremes-groups.py SEED REPS`, `extremes-signs.py SEED REPS` and `extremes-scores.py SEED REPS` compare
sums by group and X'u, when
cancellation meets columns from 1e-300 to 1e155. They found a zero norm
where the squares of a column underflow, now covered by
`test_extreme_norms` in both languages.

On Linux x86-64, each language ran the same fixtures at one and four
XtX threads with both native and GSL matrix multiplication. The GSL
build replaces XtX's GEMM and SYRK calls only. The [compiler probes](results/compiler.tsv)
exercise standalone arithmetic with GCC and Clang, including 53-bit
long double and hardware and library FMA. These checks do not establish
a guarantee for all hardware, BLAS implementations or SQL aggregates.

* [Rational references](results/oracle.tsv) covered 3,862 cells per
  configuration, including 2,834 exact checks. The largest reported
  relative error was 7.78 × 10⁻¹⁶ or less.
* [Quadratic references](results/quadratics.tsv) covered 1,809 cells
  per configuration, including 1,479 exact checks. The largest errors
  scaled by absolute contributions were 4.08, 5.43 and 2.08 × 10⁻¹⁶ for
  projection, rounded products and final sums respectively. Acceptance
  uses the per-cell [arithmetic rules](../ARITHMETIC.md).
* [Logistic fits](results/fit.tsv) used 49,608 observations with a known
  optimum and a 60-digit independent calculation of the likelihood and
  inverse information. All 96 fits converged in six steps with two rejected
  trials. The difficult basis has information condition number 2.92 × 10⁸.
  The maxima below include both languages and both thread settings.

| Maximum error | Main | Candidate |
|---|---:|---:|
| Coefficient, well conditioned | 2.22e-14 | 4.44e-16 |
| Relative standard error, well conditioned | 3.11e-15 | 2.22e-16 |
| Coefficient, nearly collinear | 2.95e-7 | 1.07e-12 |
| Relative standard error, nearly collinear | 3.46e-7 | 6.81e-9 |

These fits test one likelihood and two bases. The reduction contract alone
cannot guarantee coefficient accuracy in an ill-conditioned problem.

### Speed and memory

The completed [warm comparisons](results/products.tsv) **predate the
selected-score fix**. Later times and the final
large fits are in the [validation run](results/validation/README.md). The interrupted comparison was excluded. Each cell uses the
median of 14 calls in two processes with reversed build order, 100,000
rows, 32 continuous, 17 mixed or 32 interaction columns. Both hosts
requested matching XtX and BLAS budgets of one or four threads.

`ce3f8e43` was faster than main in 46 of 134 directly comparable cases.
It won both rounds in 41 and lost both in 83. Against `694750c2` it won
130 of 182 including prepared operations. A case count gives equal weight
to every cell regardless of its cost or frequency in real fits.

| Warm operation | Faster than main | Median time divided by main |
|---|---:|---:|
| Signed weighted Gram | 7/12 | 0.93 |
| Negative weighted Gram | 6/12 | 0.98 |
| Three-column signed Gram | 10/12 | 0.40 |
| Score | 2/12 | 1.87 |
| Three-column score before correction | 1/12 | 13.14 |
| Column sums | 2/12 | 2.13 |
| Prediction, one vector | 3/12 | 1.48 |
| Prediction, eight vectors | 4/12 | 2.00 |
| Quadratic diagonal on a design | 0/12 | 3.78 |
| Three-column quadratic diagonal | 10/12 | 0.87 |
| Quadratic diagonal on a plain matrix | 0/12 | 1.21 |
| Python C-order quadratic diagonal | 1/2 | 1.03 |

The three-column score took 8.3–27.7 times main's time on factors.
The selected reader walked rows even when a compact bucket per level
sufficed. Vincent approved a [bounded scratch exception](../CONTRACTS.md#computational-behavior)
for one response. At four workers a 32-column parent needs at most
3,328 bytes for the vector and checked sums on this build. This excludes
input storage and other existing work buffers. A disposable diagnostic
confirmed the path for both formula shapes, languages and cache states.
The selected reader remains available for exact replay. Omitted overflows,
repeats, nonfinite responses and cache history have focused checks.

The [earlier memory comparison](results/selection.tsv) is historical.
Between `694750c2` and `4555bc2d`, selecting three of 256 columns for
a Gram matrix reduced peak RSS growth from 197,684 to 56 KiB in R and
200,204 to 2,756 KiB in Python. Keep the strict protection for Gram
matrices and grouped tables. A full matrix grows quadratically.

## Architecture and backlog

The [source inventory](../audit/inventory.py) counts 57,428 maintained
production lines versus 60,284 on main, excluding synchronized copies.
The largest gain is the deletion of dynamic capture and scheduling.
Ordinary and prepared products share the checked reducer. The remaining
maintenance cost lies in binding data, deciding when compact arithmetic
is safe, and replaying exceptional results.

1. Resolve the validation checklist above. Quantify the remaining cost
   of full quadratic diagonals, dense scores and multiple responses before
   considering another kernel.
2. Investigate direct reuse of the factor maps in the row reader. Check
   the lifetime and memory cost per factor occurrence. Keep mutable
   buffers outside reusable validation.
3. Consider sharing explicit contrast tables within one call and separating
   level presentation from row membership. Include empty levels and
   distinct rows with identical labels. Check signed zero before using
   equal extrema to infer a constant column.
4. Defer independent partition blocks and general SQL contrasts until
   a workload justifies them. Keep [narrow codes](../metadata/NARROW.md)
   and [one-pass variance](../metadata/variance/README.md) retired on
   the present evidence. Preserve accuracy and structural-zero semantics.
