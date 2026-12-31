# Removing dynamic capture

See the [latest factor measurements](FACTORS.md) and the
[broader accuracy checks](CONTRACT.md).
The figures below describe the earlier builds named here.

**The branch now has one programmable route for row mathematics.**
Use ordinary operations directly or prepare a function. XtX can still
compute distinct reductions together. There is no live recorder,
partial evaluation on read, or scheduler for future host calls.

## What callers change

| Earlier code | Current boundary |
| --- | --- |
| Named operations or Python callbacks in `design_fuse` | Ordinary assignments, including solves and branching |
| R braced expressions or a Python `with` block | Write the row calculation as a function. Use `design_prepare` to bind once, or `design_compile` to reuse it on several data sets. |
| `design_compute` in the middle of a block | Call the evaluator for the needed outputs. The returned arrays are concrete. |
| Cluster score followed by a cross-product | Bind with `by` and `then`. DuckDB can return just the final matrix. |
| Grouped mean joined to each original row | Create the remote grouping with `lazy = TRUE` or `lazy=True` and multiply the grouping by its means. |
| A self-product of selected grouped columns divided by a square root | For a lazy result use `crossprod(S, columns = 2:3, normalize = 1)` or `S.crossprod(columns=[1, 2], normalize=0)`. Invalid divisors require host evaluation. |
| Automatic compression of a block | `design_cells` asks DuckDB for counts and named sums over distinct predictor inputs. The caller specifies the moments, including any squares and products. |
| SQL preview or analysis of a captured object | `design_explain(step, outputs)` reports backend, stages and reductions without querying. Use database instrumentation for actual scans and transfers. |

See the [API examples](../README.md), [compiler walkthrough](../PLANNER.md)
and [XtX.fit migration](../downstream/README.md). There is no compatibility
wrapper. A function outside the supported vocabulary must be split at
the point where host code needs actual values. Python needs source it
can inspect. The prepared SQL path is specific to DuckDB.

## Why joint execution survived

The [probe](fusion.R) submits a repeated score under two names and
observes one local program with one reduction. A score and a weighted
Gram with unrelated inputs use one program with two reductions. The
second case has no duplicate reduction to eliminate.

On a 1,200-row DuckDB table, after binding, the same two ordinary calls
issued three statements, including metadata, with two table scans in the
plans and two result rows. A joint prepared call used one statement, one
planned scan and one returned row. A separate computation of the
cross-product of 50 grouped scores also used one statement, one planned
scan and one returned row. These are observed plans on one build. They
do not guarantee physical I/O. No general SQL text merger is involved.

## Size and scope

[inventory.py](inventory.py) counts maintained source lines, including
comments and the language bindings. It excludes synchronized copies,
tests, notes and the generated site.

| Revision | C | R | Python | Total |
| --- | ---: | ---: | ---: | ---: |
| Main `4f94fb5e` | 19,624 | 24,520 | 16,140 | 60,284 |
| Before removal `77166d73` | 18,702 | 23,827 | 16,499 | 59,028 |
| After removal | 18,281 | 22,574 | 14,990 | 55,845 |

This removes 3,183 maintained lines net from the pre-removal draft and
4,439 from main. Line counts measure the surface that needs maintenance.
They cannot establish that the remaining code is easier to understand.

The removed parts include the R block evaluator, the Python recording
context, both stores of live nodes, host-call scheduling, compression
pattern matching and the open-graph branch in C. The remaining program
holds typed input references, four integers per result and instruction
triples. The two syntax readers still have different responsibilities.
Rank and truth-value checks happen during compilation. Execution retains
a single stable sigmoid instruction.

## Complete fits after removal

Four XtX and four BLAS threads, one process at a time, CPUs 0, 2, 4 and
6. Each row is the median of 17 timed R logistic fits after one warm-up.
A 101-column factor design already exists. Setup for the objective, line
searches and convergence are included. See [raw runs](retired-fits.tsv),
including iteration zero, and [fit.R](../fit.R) with `--time` and `matched`.
The main block used `4f94fb5e` with the original XtX.fit objective. The
prepared build was `571ca9b2`. The builds ran sequentially in that order.

| Rows | Main setup, ms | Prepared setup, ms | Main total, ms | Prepared total, ms | Total change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200,000 | 0.43 | 2.85 | 40.25 | 24.58 | −38.9% |
| 5,000,000 | 22.24 | 35.90 | 455.22 | 510.06 | +12.0% |

Both runs at each size converged with matching step, rejection and
call counts. The largest absolute coefficient difference was below
4e-16. Setup alone does not explain the larger fit's gap. These
measurements compare entire revisions. They cannot attribute that gap to
removing the recorder. The [earlier measurements](PERFORMANCE.md) already
showed a large-row deficit. No general parity claim follows from this
experiment.

## Checks and limits

- The R full tier completed 28,676 checks in 158 files with no failures.
  Python reported 4,789 passes,
  344 skips and 83 warnings. External SQL servers were not configured.
  After the last cleanup of private sparse grouping code, 285 focused
  Python tests passed. The full Python count precedes that cleanup. The [R](R-migration.md) and
  [Python](Python-migration.md) inventories map 33 former schedule
  fixtures to new tests and list behavior that went away.
- The compiler passed 100,000 valid programs and 100,000 mutations
  under ASan and UBSan. The two copies of the C core match the source.
  The website built, including its executable examples. The local-link
  check found no missing pages.
- [Exact references](oracle.py) gave a largest scaled gap below
  1.02e-15 on the small dense and factor product cases at one and four
  threads. The separate ill-conditioned fit check had larger differences.
  [Estimator checks](../validation/README.md) passed in memory and on
  DuckDB in both languages. The downstream rehearsal applied a patch to a
  disposable copy. It did not change or fully test XtX.fit.
- A migrated test caught a lost unit in a weighted grouped score. A single
  local grouping now uses the compensated transpose product where eligible.
  Exact checks include cancellation at 1e16 and 1e20. Random weighted sums
  are checked against dense column sums with a bound based on the sum of
  absolute terms. The previous bitwise comparison to sequential addition
  specified a different rounding order. Unweighted row-order checks remain.
- Automatic sparse division and arbitrary block compression are gone.
  Group metadata may require a separate query. Python standardization
  can use separate mean and deviation joins. The prepared evaluator
  does not reproduce runtime profiling or automatic fallback.
- **Numerical work is still open.** Ordinary database sums can
  lose a unit under severe cancellation. Prepared DuckDB reductions
  handle the integer fixture and now retain product corrections. See [the numerical checklist](NUMERICS.md)
  and [issue #43](https://github.com/vincentarelbundock/XtX/issues/43).
