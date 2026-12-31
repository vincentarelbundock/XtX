# Forward fusion with requested row outputs

**First prototype.** Let a compiled expression register have an output destination. This one change would let the weighted row program return fitted probabilities, residuals, weights, or other eligible row expressions while also feeding its reductions. It applies to any supported model using those operations. It requires no logistic-specific instruction and no new hardware threshold.

## Probe of the current builds

I used `plan_text()` from [the R fixtures](../../r/inst/tinytest/helpers.R) with both the dense and factor designs. I also inspected `_plan(_state(outputs))` and `explain(..., analyze=True)` on a 10 × 4 Fortran-order Python design with SciPy expit. The test expression was equivalent to this R block.

```r
design_fuse({
    eta <- X %*% b
    mu <- plogis(eta)
    w <- mu * (1 - mu)
    list(fitted = mu,
         score = crossprod(X, y - mu),
         information = crossprod(X, w * X),
         variance = diag(crossprod(X, w * X)),
         loss = sum(log1p(exp(eta)) - y * eta))
})
```

| Outputs and spelling | Observed planner behavior in both languages |
|---|---|
| All five as above | Separate row arithmetic, batched reductions, duplicate Gram copied, diagonal extracted |
| Omit fitted | One compiled ROWS step for information, score and loss, then the same full copy and diagonal extraction |
| All five using explicit weights in both cross-products | Separate row arithmetic and batched reductions, vector extracted directly from the Gram |
| Explicit weights and omit fitted | ROWS plus the diagonal vector copy |

The NumPy forms tested were `X.T @ (w * X)` on an XtX design and `X.crossprod(weights=w)`. The difference matters because ordinary NumPy array broadcasting can scale columns instead. This is a plan inspection, not a timing claim.

A useful immediate improvement is to bind `G <- crossprod(X, w * X)` once and return `G` and `diag(G)`. The graph then has one Gram producer. The requested diagonal in this example is the diagonal of information. It is generally different from the diagonal of its inverse.

## What blocks a shared pass

* [compile and row_program](../../c/src/plan.c) already compile eta, the logistic link, weights, response and loss into one memoized bytecode graph. The reader check rejects every requested internal node, including mu. The existing numeric panel permits its projection to escape, but has no general expression-store operation and deliberately leaves full Grams to the existing kernels.
* [schedule and plan_copies](../../c/src/plan.c) recognize an explicit weighted Gram for diagonal projection. A row-scaled self-product can be identified by `gram()` yet is not a literal self cross in the backward rewrite. The two full-product expressions then have a common producer and a full copy. When the only reader of that second product is the diagonal, this copy can cost another 8p² bytes for doubles.
* In [tiles.c](../../c/src/tiles.c), `evaluate()` already knows the global row offset and `eval_expr()` can save register values. The existing ROWS callback passes no save destinations. The numerical and structured paths both call this callback.

## Smallest general extension

1. Normalize supported Gram expressions to one description of design, row scale and validation obligations. Keep a pointer to the original operation for fallback. When a live equivalent full product exists, satisfy a diagonal-only reader from it. Otherwise send that demand to the diagonal kernel. Reuse the scale checks in `split()` and `gram()`. A scalar scale need not satisfy a vector weight contract. Do not elide a required check or conflate independently materialized values. When a scaled product is eliminated, recompute liveness so its scale node cannot trigger an extra materialization.
2. After compiling the reduction roots, identify marked registers whose graph values must survive. Initially admit only requested, shape-known double vectors and single columns. Encode output node, register and rank in a common store list. Use the host's shape and label rules. Skip the synthetic scaled design node marked by `row_program()`, which has no expression register. Continue declining unsupported escapes. A future stage can store values needed by external downstream readers using the same mechanism.
3. Keep ROWS as the physical route for a full weighted Gram. The host allocates destinations once and pins the buffers. For each worker, store from register j into its destination at global row `first + off`. Panel scratch currently uses tile-relative offsets. Never rebase a shared pointer in the worker. Avoid a second n-vector for a kept register. Use the same store descriptor in PANEL for expressions beyond eta.
4. Keep the existing blocked dense, indexed and structured contractions, including term-pair moments for factors. A shared logical pass means one evaluation of each row expression per block. It does not guarantee one physical read of every design value. Complete all workers, validate every result and then publish all outputs together. On refusal discard partial buffers and mark every owned output declined before replanning.

For this graph, persistent numeric outputs require n + p² + 2p + 1 doubles. Worker scratch for the existing contractions, packed panels and partial sums is additional. Storing mu adds the unavoidable n-vector. A dense p² accumulator per worker can still dominate peak memory. There is no reason to allocate a second p² result merely to extract the diagonal.

## Merge checks for this extension

* Add paired R and NumPy fixtures for the four rows in the table, explicit reuse of G, two requested registers, mixed vector and column shapes, repeated readers, and a result consumed in a later stage. Confirm execution as well as the preview. Existing tests in [R](../../r/inst/tinytest/test_tile_dispatch.R) and [Python](../../python/tests/test_tile_plan.py) deliberately expect some kept intermediates to block fusion.
* Compare all outputs and metadata against separate evaluation, including named coefficients, signed weights, integer outcomes, factor contrasts, missing values, rank-changing broadcasting, non-contiguous inputs and multiple worker counts. Never replace the written loss by a numerically stable alternative silently. For example, exp(1000) overflows and the host can warn. Exercise a failure at the final row, interruption and a second request after a previously computed value was changed.
* Benchmark returning mu, omitting mu, explicitly binding G, spelling the product twice and using independent coefficients. Track full Gram allocations, register stores, actual fallback attempts, planning time, elapsed time and peak RSS. Use the current ROWS kernel without escapes as a negative control. Only adopt the extension when it preserves that path and does not regress expensive unsupported graphs.
