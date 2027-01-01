# Architecture review and deletion plan

Start with the [current architecture and deletion audit](DELETION.md),
[storage status](../SPEC-design_matrix_metadata.md) and [arithmetic target](../ARITHMETIC.md).
The sections below document earlier revisions.

See [the five consolidation changes and their original probes](NEXT.md) and the [comparison
against main](../study/branch-comparison.md). The [numerical contract](NUMERICS.md)
covers safeguards and remaining limits. See also the earlier
[factor measurements](MARGINS.md) and [accuracy checks](CONTRACT.md).
The figures below describe the earlier builds named here.

**Implemented on the architecture branch.** Read the
[removal report](RETIREMENT.md) for the current API and results.
The review below records the decision against the earlier draft.
Source paths and line numbers in the original review refer to that revision.

**Keep joint execution. Retire `design_fuse()` in stages. Keep the PR in
draft.** An estimator author can already write a normal function, compile
the supported reductions, and request just the results needed for this
step. Make that the only programmable interface alongside ordinary
algebra. A one-shot user can call the bound function once. Another
wrapper around a function would add a name and preserve little of the
dynamic block's useful behavior.

This review covers the code at `da3c1a3c` on [PR #41](https://github.com/vincentarelbundock/XtX/pull/41).
The comparison build of main was `4f94fb5e`. Review work started at
`831b667e`. The API retirement below is a proposal. The reviewed build still
provides ordered calls, dynamic blocks, explicit computation and plan
inspection. The existing restriction on R braced code and the loss of
SQL batching for ordered arguments are real changes from main.

## Why duplicate removal cannot replace fusion

1. **Identical mathematics.** Two names for the same prepared score now
   share a reduction. The R probe counted one row instruction and one
   reduction. The dynamic block with that expression written twice still
   used two reductions. If the user only needs the value twice, assigning
   it once is simpler.
2. **Different mathematics.** A score using `u` and a weighted Gram using
   `w` have no duplicate expression to remove. On DuckDB, ordinary calls
   and the default R block planned two scans. A prepared function and an
   opt-in block planned one. A grouped score followed by its cross-product
   returned just the final matrix in one SQL row. All of this works
   without a SQL text merger.
3. **Different materialization.** On a five-million-row factor problem,
   requesting the score and Hessian together took 16.68 ms versus 23.75 ms
   separately in R and 17.37 versus 22.83 ms in Python. Separately means
   two calls to an already prepared function. During a line search, asking
   only for the objective or score can avoid a Hessian entirely. The
   24,000-column test succeeded under a smaller memory limit than that
   matrix alone would require.

The [proposal and worked regression](FUSION.md) compare three designs,
trace the current paths and give the deletion order, required tests and
reasons to stop. [fusion.R](fusion.R) makes the plan and scan claims
repeatable. These are program submissions and planned scans. They do
not measure physical I/O or guarantee one traversal for every program.

## What changed in this review

* **One ordinary matrix interface in Python.** Consolidated signatures,
  transpose dispatch, shape, selection and dependency traversal. Kept
  distinct kernels for combinations and subsets where algebraic
  distribution changes the answer.
* **Shared R dispatch.** Combined summary and cross-product methods,
  factored out repeated graph and argument handling and corrected
  finite-entry checks that could mistake an overflowing sum for bad
  data.
* **Shared native behavior.** Deleted the unused contrast-map adapter,
  unified the fork guard, carried arithmetic corrections through merges
  and gave factor scores, response columns and implicit ones the same
  reduction. Kept threaded BLAS for numeric matrix operands.
* **One documented prepared interface.** Exported `design_compile` and
  `design_prepare` in both packages, removed private aliases, migrated
  examples and live experiments, added output reuse and rebuilt the
  website, help, reference pages and search index. A source-file
  Python function is still required for inspection.

The [implementation inventory](CORE.md) counts **59,028 maintained
production lines**, down 1,256 from main. This review removed 983 and
added 856 for a net reduction of 127. The increase of 359 Python lines
relative to main matters. This is genuine local consolidation and a
modest overall reduction. The 2,983 lines in the principal host graph
and block files include active shared machinery. They are a review
surface. Deleting all of them would break ordinary operations too.

## What should go next

| Priority | Work and responsible layer | Exit check |
| --- | --- | --- |
| 1 | Move ordered R arguments and Python callbacks to normal assignments in examples and downstream packages. | Preserve dependency order, exceptions and database transfers. Then drop both small ordered evaluators. |
| 2 | Move repeated row algebra to ordinary functions. Host code owns iteration, solves and output choice. | Complete fits, line searches, uncertainty and peak memory must work on the replacement. Reuse validated data across programs. |
| 3 | Complete group relations, compression eligibility and preview outside live capture. | No unexpected transfer of a group table. Separate keys. No replay of a submitted query. No change to cancellation fixtures. |
| 4 | Delete the dynamic graph runtime and the open branch of the C planner. | Compile and run the examples and ordinary primitives without importing or installing the dynamic evaluator. Count remaining production code again. |

Keep native callbacks, matrix-free operations, host-specific fallbacks
and the direct SQL renderer. The most important open migration case
is grouped work that needs a lookup or another operation after a group
aggregate. The supported `by` and `then` products already solve clustered
meat. They do not replace every grouped transformation. Requiring a
model-specific escape hatch would be a reason to revisit the boundary.

## Checks and release decisions

| Check | Observed result |
| --- | --- |
| Extended R suite | 29,083 checks, zero failures across 160 files with four workers. |
| Extended Python suite | 4,907 passed, 349 skipped, 83 warnings with three workers. |
| Exact references | Dense and factor scaled errors below `1.02e-15` and `1.90e-16`. Both hosts recovered a unit amid cancellation at `1e20`. |
| Complete estimators | R and Python passed locally and on DuckDB. Included Gaussian and logistic ridge, Poisson, penalised splines, two predictors with signed curvature, leverage, HC1 and one- and two-way cluster covariance. |
| Downstream rehearsal | All 12 resident solver fits converged in a patched copy. Maximum absolute coefficient gap versus `glm.fit` was below `2.71e-8`. The XtX.fit checkout was left unchanged. |
| Whole R fit, including setup | 200k rows, 39.54 → 25.83 ms. 5M rows, 475.55 → 524.59 ms. Same iterations and rejected trials. |
| Build and documentation | Both packages rebuilt, synced C copies verified and local site links checked. |

Tests used the full tier on Linux, with XtX defaults explicitly set to
two threads per test worker. Individual tests override them. Python
skips and platform-specific or unconfigured external database paths
limit the evidence. One interim editable Python run overlapped a header
change and its subprocess build failed. A clean synchronized build passed
the focused fork test and the full run above.

**Open release questions.** Keep [#43](https://github.com/vincentarelbundock/XtX/issues/43)
open until the product residual and range tests cover platforms without
wider long double and more BLAS implementations. Large factor steps
still lose to main. On the two-factor 5M case the prepared step was
about 1.63× main in R and 1.93× in Python. Resolve or explicitly accept
those costs. Profile the CPU-affinity sensitivity of Python dense
products separately. Neither smaller code size nor a warm timing
justifies removing a faster or more accurate path.

## Detailed evidence

* [C, native bindings and reachability](CORE.md), [R](R.md) and
  [Python](Python.md). Host reports describe their individual passes.
  The final test results and API recommendation are above.
* [Public API and limitations](API.md), [pipeline guide](../PLANNER.md),
  [documentation](Documentation.md) and [reference examples](../README.md).
* [Numerical rules and exact references](NUMERICS.md), [estimator
  validation](../validation/README.md) and [downstream patch and
  migration table](../downstream/README.md).
* [Benchmarks with costs and caveats](PERFORMANCE.md), [run guide](Benchmarks.md),
  [step timings](steps.tsv) and [fit timings](fits.tsv).
