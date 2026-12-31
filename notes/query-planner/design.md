# A pass with multiple consumers

## The user's model

Ask for final values. A prediction is a column of numbers. It might be returned, consumed by the next operation, or both. Only a returned column or a value that must survive the current pass needs storage for all n rows.

For instance, with a coefficient vector already in hand, compute fitted values, a residual score, squared error and a weighted diagonal.

```r
design_fuse({
    fit <- D %*% b
    err <- y - fit
    list(fit, crossprod(D, w * err), sum(err * err), gram_diagonal(D, weights = w))
})
```

| Value | Who reads it | Where it can live |
|---|---|---|
| Packed rows of D | Projection, score, diagonal | One panel per worker |
| fit | Caller and subtraction | Write directly into the requested output slice, then read that slice |
| err | Score expression and squared error | One panel |
| w | Score expression and diagonal | Borrow the input slice |
| w × err | Score | One panel |
| err × err | Sum | One panel or an immediate update |
| Score, diagonal, squared error | Caller | Two p-vectors and one number, plus private partials as needed |

A model fit introduces a barrier. If b is the result of a solve using all the observations, no worker can evaluate the final residual on the first row until the solve is complete. Producer sharing still applies independently on both sides of that barrier. A true one-pass replacement using algebraic identities can change cancellation behavior.

## Where it fits

The existing [C planner](../../c/src/plan.c) already finds live operations, assigns stages, recognizes equivalents, schedules drops, and retries declined operations. Keep it. The critical extension is to give one ready group a variable number of consumers.

* [row_program](../../c/src/plan.c#L347) has fixed output roles for a Gram, one response and one sum. It declines when a compiled value is itself requested or has an additional reader. This keeps temporary values private. An explicit store for a requested projection and a list of reductions remove that restriction.
* [plan_pairs](../../c/src/plan.c#L450) can combine a Gram with several responses. The direct pair kernel is a useful implementation for this specific algebra. [plan_predictions](../../c/src/plan.c) matches a projection to a quadratic. Matching one family first can hide sharing between families.
* [plan_reductions](../../c/src/plan.c#L651) schedules remaining same-stage operations together. [R](../../r/R/graph.R#L341) and [Python](../../python/src/XtX/_graph.py#L577) still invoke individual functions. A shared step alone says nothing about how many times the in-memory C kernels decode D.
* [xtx_tiles_collect](../../c/src/tiles.c#L560) already shares packed rows across derivatives, products, scores and diagonals. Some extra reductions force serial execution because their outputs are shared. General structured tiles have fewer capabilities. The numeric path can scale its packed X in place for a positive curvature. This is safe only after every reader of the original panel has finished.
* [R recording](../../r/R/graph_plan.R) and [Python lowering](../../python/src/XtX/_plan.py) need to preserve the semantics of column sums, grouping and store requests. Some are opaque host operations today. This study did not change either public API.

## Proposed production design

1. **Normalize only pure operations.** Intern each expression once using its operation, signed operand ids, result type, dimensions, recycling rules, scale order, row identity and missing-value semantics. Use stable graph ids for outside operands. Avoid rescanning arrays for equality. A complete row-domain key includes subsets and their order, scale and combined-design descriptors. Keep unknown callbacks, mutation, random inputs and external operations opaque.
2. **Plan inside a ready stage.** Starting at requested and still-needed nodes, walk backwards to a design, external vectors or a completed value. Stop at a reduction feeding another row operation, an unavailable operand or a host barrier. Collect all eligible consumers of one design view before committing to any pair. Keep unrelated graphs independent. Multi-design row expressions can stay on the existing path.
3. **Describe expressions and outputs separately.** Reuse the [expression instructions](../../c/include/xtx_core.h#L526). Each output names the graph id, expression register, operation and optional grouping or weight register. Support several stores and reductions referencing one instruction. Track outside readers in the existing use counts. Allocate scratch by last use. The prototype allocates one register per instruction for simplicity.
4. **Remove unnecessary work before selecting a kernel.** Reuse a compatible diagonal from a requested full Gram. Coalesce equal products. Multiple plain transpose products are columns of a single existing operation when conversion, copying and numerical order are safe. A normal-equation request can use the existing direct Gram pair. No full response square, dense dummy expansion or extra full-size weighted design is implicit in the logical plan.
5. **Choose by representation and required arithmetic.** For eligible numeric terms, give read-only BLAS panels to all consumers. For a design with factor terms, preserve the current moment, indexed or row kernels. A future factor implementation could share level codes and numeric products and update level totals for each consumer. Apply contrasts after the pass. Only combine operations whose representation supports the required ordering and memory policy. Let the current specialized routes cover every remaining operation.
6. **Make memory explicit.** Per worker, account for input and scratch panels, live expression registers, all private outputs and second-level totals. Charge conversion buffers, concatenations and emitted values once per owner. In the prototype, B rows, p columns and k instructions require up to 16Bp + 8Bk bytes of numeric panels and registers, plus offsets and reduction storage. A group with G levels needs 8Gp bytes per private result before any secondary totals. A Gram needs 8p². Reduce worker count or split consumers before committing allocations. Existing per-reduction guards alone cannot bound total peak memory.
7. **Preserve semantics on decline.** Complete preflight before publishing any values. Keep inputs alive until the entire step succeeds. On unsafe arithmetic, missing group semantics, unsupported shapes, or an unavailable layout, retry just the affected step through the existing decline mechanism. Never run host effects twice. Preserve R dimnames, Python vector shapes, independence of mutable outputs and user-visible warnings. Honor interrupts and restore BLAS thread limits on all exits.

## What to implement first

Start with one in-memory numeric design, eligible finite inputs, pure row expressions and a list of stores, sums, transpose products and weighted diagonals. Keep the existing Gram pair and quadratic implementations. Add a shared preparation lifetime for converted numeric columns in the same stage. Use one internal representation across R and Python. Extend the existing expression interpreter and tile scheduler to avoid shipping a second compiler and executor.

Before enabling it, match standalone operations and both hosts on aliases, repeated roots, coefficients with names, matrix and vector responses, mixed integer and logical arithmetic, signed zero, missing data, overflow, cancellation, invalid group ids, interrupted execution, retries, zero-length dimensions and non-contiguous arrays. Include order-sensitive subset and threading checks. Use randomized stage schedules and assert no live output is dropped or executed twice. Benchmark with BLAS controlled separately from application workers and with production deduplication. Count decoded panels, input conversions, emitted bytes, peak native scratch, worker teams and reasons for declines in diagnostic builds.

The study has no evidence justifying a new row-count, width or operation-count crossover. If the numeric path succeeds, the harder follow-up is sharing the **factor representation** without losing the specialized algorithms that already avoid reconstructing most of the matrix.
