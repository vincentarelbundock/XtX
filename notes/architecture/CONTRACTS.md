# What an XtX operation promises

An optimization should improve a mathematical operation for every caller
that meets its conditions. Describe those conditions in terms of the inputs.
For example, one group per row lets a sum update one bucket per row. The
name of a model or a caller gives no such guarantee.

## Mathematical results

* A dense model matrix preserves row and column identities, order, contrasts,
  labels, and the names, values and meaning of its metadata. Compare R
  attributes by name. Their insertion order is incidental. Class order
  and the order of levels within an attribute can carry meaning.
* Ordinary finite entries match the reference construction exactly,
  including the sign of zero. Division can observe that sign. In R the
  reference is `model.matrix()`. In Python it is Formulaic subject to the
  documented dtype and category rules. XtX promotes narrow numbers before
  computing interactions. Sparse output can omit either sign of zero.
* Preserve missingness and nonfinite arithmetic, including R's distinction
  between `NA` and `NaN`, and the sign of infinity. NaN payload bits are
  immaterial. An implicit zero **in a design** still participates in
  operations such as `0 * Inf`. In R's sparse contrast product
  `crossprod(W, X)`, a stored weight selects a design row even if the
  weight is zero. An absent entry omits that row from the sum.
  Prepared calls reject invalid active inputs and intermediates.
  An unrequested expression cannot cause a failure.
* Keep the rounding boundaries of the expression. A completed scale rounds
  before the next scale. See [weights and row scales](ARITHMETIC.md#row-scales-and-weights)
  for the distinction between a design entry and a factor in a product.
  In a local statistic, a separate weight enters the checked dot product.
  An explicit row scale produces a rounded entry before the sum.
* A grouping fixes membership, row alignment, empty groups, labels and
  presentation order. Local grouped sums and products with the corresponding
  indicator use the same checked sum. For a group containing
  `2^60, 1, -2^60`, both return 1. A mean divides by its own count or
  weight sum. Neither a global sum nor another grouping can in general
  be recovered from rounded group totals.

## Numerical results

* Judge each reduction against its mathematical reference. The
  [arithmetic contract](ARITHMETIC.md) specifies the accuracy target per
  output cell, its assumptions, range treatment and scope. Use analytical
  answers, exact sums, or an independent dense calculation with a justified
  error bound. A previous implementation is a useful comparison for speed
  and regressions. Its rounding errors never define a correct answer.
* Require repeatability of XtX's local arithmetic with fixed inputs,
  representation, build, hardware, numerical libraries and thread settings.
  Selecting extra outputs of the same prepared calculation must leave the
  original outputs unchanged. Symmetric self-products must be exactly
  symmetric.
* Across thread counts, kernels, representations and builds, test each
  answer for accuracy. Summation order, worker boundaries, intermediate
  layouts and last bits may change. Agreement between two implementations
  cannot catch a shared error. Disagreement cannot prove which kernel ran.
* Apply the relevant stability or backend rules to QR, variance, SQL,
  external BLAS and host callbacks. SQL engines choose their own aggregate
  order. The local per-cell target does not imply a relative error bound
  for fitted coefficients.

## Computational behavior

* [Storage](SPEC-design_matrix_metadata.md) determines the lifetime of
  cached facts. Validate borrowed buffers on use. Share immutable owned
  buffers and their validation. Selection and replacement must preserve or
  invalidate dependent facts. Equal dimensions or level names alone never
  establish identical row membership.
* Test resource limits directly. Examples include evaluating a quadratic
  diagonal without an `n × n` matrix, computing a selected result without
  allocating the full result, and grouping without a dense indicator.
  Preserve checks for unused inputs, bounded scratch and SQL transfer
  volume. A forbidden allocation or read matters even when the numbers
  are correct.
* Test an implementation directly when verifying its preconditions,
  arithmetic or safety. Public behavior tests can allow a different kernel
  to satisfy the same contract. Avoid inferring dispatch from call names,
  worker partitions or rounding artifacts. Use
  [controlled measurements](metadata/PROFILING.md) to evaluate speed and
  memory, including setup and one-shot use.
