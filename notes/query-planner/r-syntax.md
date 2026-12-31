# What the R recorder actually sees

I probed the local R build after diagonal projection and panel fusion, using one worker. I checked planning with `plan_text()` from [the test helpers](../../r/inst/tinytest/helpers.R) and inspected the live node names and completion state on entry to `xtx_graph_run` in a separate disposable R session. This distinction matters because a preview taken after recording can miss a matrix that has already been materialized.

`E` denotes an XtX design over a dense, named 40 by 3 double matrix. `M` denotes the plain matrix itself. `V` is 3 by 3, `b` is a length-three vector, and `w` and `y` have length 40. The observations below are for braced, uncompressed, in-memory blocks.

| Expression in design_fuse | Observed behavior |
|---|---|
| `G <- crossprod(E); list(diag(G), t(E) %*% y)` | The planner emits one panel for the diagonal and response. The full Gram is dead. |
| `diag(t(E) %*% E)`, `diag(crossprod(E, weights=w))` | Direct Gram diagonal. The qualified calls `base::diag(crossprod(E))` and `diag(base::crossprod(E))` also recorded the product and diagonal. |
| `diag(crossprod(E, w * E))` | Records multiplication, cross and extraction. The full cross-product survives. The same weighted operation with explicit weights already skips it. |
| `sum(diag(crossprod(E)))` | Direct diagonal followed by a sum. This already avoids quadratic storage. |
| `crossprod(E)[, 2]`, `crossprod(E)[2, 3]` | Full Gram followed by host indexing. The recorder sees the index operation. C lacks an index descriptor. |
| `crossprod(E) %*% b`, `sum(crossprod(E))`, `t(b) %*% crossprod(E) %*% b` | Full Gram followed by the requested algebra. |
| `solve(crossprod(E)) %*% b` | Full Gram, inverse and product. Direct `solve(crossprod(E), b)` returns a vector while the product returns a one-column matrix. |
| `sum(E %*% b)` | Product followed by sum. A scalar destination alone does not trigger a row program. |
| `diag(E %*% V %*% t(E))` | The second product was already computed before final subsetting. This currently risks allocating an n by n matrix while recording. |
| `rowSums(E %*% V)` | No nodes in the final graph. The unrecognized outer call is a barrier. |
| `t(t(E))` | Returns the underlying XtX design directly. There is no remaining transpose pair to simplify here. |
| `diag(crossprod(M))` | The block produced the correct numeric result with zero nodes. In a mixed expression this branch contributes a completed value. |

The five-output logistic example recorded the requested probability, score, information, variance and loss. In the spelling with `ww * E`, I saw a copy between equivalent cross-products, followed by diagonal extraction. With `weights = ww`, the planner took the diagonal from the Gram. Neither spelling emitted a single shared row program for the five results.

## Priorities for the frontend

1. **Preserve a main-diagonal request before asking for shape.** [The recorder](../../r/R/fuse_block.R) calls `is.matrix()` for unrecognized deferred products. [The node method](../../r/R/graph.R) can then call `design_compute()` if axes are unknown. Capture a proven matrix product before that probe and describe a transposed design's axes by swapping its parent's axes. Preserve the distinction between extracting the diagonal of a matrix and constructing a diagonal matrix from a vector. A named `names=FALSE` argument also changes the result. Require tests that no premature computation occurs, even before the final plan is produced.
2. **Normalize explicit and implicit row scaling once.** Reuse the C planner's existing Gram analysis for a product with a scaled design. Preserve validation of row counts, recycling, logical values, warning behavior and weight type. A scalar multiplier of a design is not generally valid as a vector of explicit weights. Keep an independently requested scaled design available.
3. **Represent indexing and reductions explicitly.** Start with valid positive in-range integer positions on a known axis. Carry indices in requested order, repeats, omitted axes, `drop`, and names. For example, `[, c(3,1,3)]` returns column names in that order with a duplicate. Leave unknown indices, names, negative or logical indexing and out-of-range errors to the existing host path initially. Give ordinary `rowSums` a recorder entry for supported operands and arguments. Validate `dims` and `na.rm` before optimizing.
4. **Keep the syntax boundary explicit.** A plain numeric expression with no XtX operand runs eagerly today. `D <- design_matrix(M)` before the block is the existing opt-in. Transparent interception of all base matrices would change when errors and dispatch occur. Preserve user functions that happen to share a name with a base function, and custom S3/S4 classes, outside the sanctioned recorder path.

## Checks before enabling further identities

Test graph shape, execution and result attributes separately. Include requests for both a product and a slice, materialization before a second request, duplicate slices, nonsymmetric V, zero columns and rows, missing values, overflow and signed cancellation. Check dimensions, names and condition behavior against the ordinary expression. For a trace, eliminating an O(p) vector after eliminating an O(p²) Gram is a secondary optimization. Summing all squared cells directly can change both rounding and the order in which errors surface.
