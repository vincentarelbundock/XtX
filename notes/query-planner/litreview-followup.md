# What to borrow from the matrix planner review

Source locations below refer to the local synthesis in
`~/Downloads/matrix-planner-litreview/litreview.qmd` and its sibling
`summaries/` directory. These are design hypotheses for in-memory XtX.
The papers' speedups do not establish that a rewrite pays here.

## Apply to the current planner

1. **Combine consumer requirements before choosing a kernel.** FRODO,
   Halide and SPORES (lines 94–156, 228–248) suggest a reverse pass over
   reachable nodes in [plan.c](../../c/src/plan.c). Two diagonal readers
   should jointly permit eliminating their Gram. Returning the Gram too
   should force one full computation. Preserve paired indices and separate
   rectangles for disjoint requests. Taking the Cartesian product of the
   selected rows and columns turns a diagonal into a full matrix. Preserve
   order and duplicates when gathering outputs. Track index and control
   inputs even if they contribute no returned values.
2. **Measure allocation separately from demand.** Halide distinguishes
   required results from actual storage and reads. In the
   [guard experiments](guard/README.md), count padded panels, scratch
   space per worker, live selectors and extraction copies alongside
   final outputs. A short result can still require a large temporary.
3. **Count shared work once.** Bohrium, SystemML and ReMac (228–315)
   suggest comparing distinct reads and materialized intermediates across
   a whole group. Four compatible reductions save at most three input
   passes. Counting every pair predicts six. Check whether sharing
   displaces [specialized reductions](../../c/src/rows.c) or expands a
   sparse design. Compare against independent kernels at one and many
   workers before adding a planning decision.

## Experiments worth keeping

- Morpheus, LMFAO and F-IVM (316–371) suggest sharing counts, within-group
  sums and observed level pairs among categorical reductions with identical
  group keys. Start with [mixed designs](mixed.md). Check contrasts, dropped
  levels, missing rows and zero times nonfinite values against both hosts.
- Linnea and OLS-grid (382–421) motivate batching compatible right-hand sides
  within a graph. Reuse requires matching factorization, row selection,
  pivoting, rank tolerance, dtype and error behavior. Keep mutable arrays
  out of cross-call caches. See [solver experiments](solvers.md).

## A QR shortcut to avoid

The Columbus discussion (422–431, `summaries/columbus2016.md`) prompted
a local check. For thin unpivoted QR, selecting arbitrary columns F leaves
a rectangular R[:, F]. Keeping only its leading square triangle can lose
information. For full column rank, factor R[:, F] = Qf U and solve
U b = Qfᵀ(Qᵀy) instead.

Using NumPy default_rng(920), drawing standard normal X of shape (50, 4)
then y of length 50, the maximum absolute coefficient errors against
lstsq(X[:, F], y, rcond=None) were

| Zero-based F | Truncated triangle | Small QR |
|---|---:|---:|
| 0, 1, 2 | 8.3e-17 | 8.3e-17 |
| 0, 2, 3 | 30.15 | 1.5e-16 |

This counterexample rules out the shortcut. A production implementation
would still need pivot remapping, rank checks and benchmarks.
