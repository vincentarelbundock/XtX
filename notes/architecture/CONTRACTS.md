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
  [arithmetic contract](ARITHMETIC.md) specifies the error bound of each kind of
  output cell, its assumptions, range treatment and scope. Use analytical
  answers, exact sums, or an independent dense calculation with a justified
  error bound. A previous implementation is a useful comparison for speed
  and regressions. Its rounding errors never define a correct answer.
* Require repeatability of XtX's local arithmetic with fixed inputs,
  representation, build, hardware, numerical libraries and thread settings.
  Selecting extra outputs of the same prepared calculation must leave the
  original outputs unchanged. Self-products must be exactly symmetric
  where they are finite. Cells that meet a missing or infinite value take
  the order of the host for `X'(w * X)`, which need not be symmetric.
* Across thread counts, kernels, representations and builds, test each
  answer for accuracy. Summation order, worker boundaries, intermediate
  layouts and last bits may change. Agreement between two implementations
  cannot catch a shared error. Disagreement cannot prove which kernel ran.
* Apply the relevant stability or backend rules to QR, variance, SQL,
  external BLAS and host callbacks. SQL engines choose their own aggregate
  order. The local bound per cell does not imply a relative error bound
  for fitted coefficients.

## Computational behavior

* [Storage](SPEC-design_matrix_metadata.md) determines the lifetime of
  cached facts. Validate borrowed buffers on use. Share immutable owned
  buffers and their validation. Selection and replacement must preserve or
  invalidate dependent facts. Equal dimensions or level names alone never
  establish identical row membership.
* Test resource limits directly. A quadratic diagonal must avoid an
  `n × n` matrix. Grouping must avoid a dense indicator. A selection
  must avoid the full parent result, including a full Gram matrix or
  group table. Keep unused inputs inactive and limit SQL transfer.
  This remains an open requirement for ordinary R remote subsets.
  [Materialization and cross-products](../../r/R/subcols.R),
  [weighted or grouped sums and means](../../r/R/statistic.R) and
  [Gram diagonals](../../r/R/diagonals.R) can still select from a
  completed parent result.
* One bounded exception applies to a selected score with a single response.
  For an owned, unscaled design with no grouping or row selection, XtX
  may use all level buckets of active indicators and one parent-width
  vector as scratch. The worker sums and vector together must fit the
  reduction budget (256 MiB), and the number of columns times the worker
  count cannot exceed the row count. Validate only active inputs, reuse
  their finite scans when available, and check codes during decoding.
  Return and retry only requested positions. An omitted level may overflow
  without affecting the result. A warm cache must leave the answer unchanged.
* Test an implementation directly when verifying its preconditions,
  arithmetic or safety. Public behavior tests can allow a different kernel
  to satisfy the same contract. Avoid inferring dispatch from call names,
  worker partitions or rounding artifacts. Use
  [controlled measurements](metadata/PROFILING.md) to evaluate speed and
  memory, including setup and one-shot use.
