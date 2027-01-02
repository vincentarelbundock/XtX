# Retire capture in stages and keep joint execution

**I would make the ordinary function the only way to request a reusable calculation.
I would retire both forms of `design_fuse` after moving their remaining useful
behavior.** Adding a third spelling for a one-shot function buys little.
Today a package author can already call the evaluator once. Ordinary calls
remain useful for one-off calculations and as a reference.

This proposal describes the build before removal. The
[implementation report](RETIREMENT.md) records which decisions changed.
The current [probe](fusion.R) checks the surviving routes. To repeat
the block measurements, use the script and package from `77166d73`.

## What the code actually does

There are five different savings. Each has a different condition for correctness.

| Saving | Concrete example | Who should own it |
| --- | --- | --- |
| Reuse one expression | Repeated `exp(v) + 1` after a projection | Compile a pure operation with identical numbered operands, type and rank once. |
| Reuse a reduction | Two names for the same score | Compute one result and give each caller a usable result in the requested order. |
| Share row work | Compute a score and Gram with different vectors | A traversal over aligned rows can feed independent accumulators. It needs no repeated arithmetic. |
| Keep intermediates out of memory | Use a prediction and its residual in a loss, score and Hessian | The executor can discard a tile after its consumers finish. Exposing the full residual changes the problem. |
| Keep work at the source | Cross-product of cluster scores | Two logical aggregates can run in a single SQL statement. The host receives the final matrix. |

A sixth property, avoiding work through output selection, is especially useful
during line search. It requires knowing the requested outputs **before**
execution. Caching every result of a previous call is wrong when coefficients
or row inputs change. Compiling once saves setup but does not guarantee shared
work between calls.

### Separate probes

Run [fusion.R](fusion.R) from the repository root with the draft installed.
On 1,200 rows, the two requests were `crossprod(X, u)` and
`crossprod(X, X * w)`. The row expressions are unrelated. The only common
input of substance is the design. The local block and prepared function
both submitted **one program, two reductions, two row instructions**.
An isolated raw score can enter C directly, bypassing the host's
program submission hook.

| R request on a warmed DuckDB design | Statements | Source scans in EXPLAIN | Rows sent back |
| --- | ---: | ---: | ---: |
| Two ordinary calls | 3 | 2 | 2 |
| Named expressions | 3 | 2 | 2 |
| Default braced block | 3 | 2 | 2 |
| Block with `xtx.sql_rows = TRUE` | 1 | 1 | 1 |
| Prepared function | 1 | 1 | 1 |
| Prepared score by 50 groups, then score cross-product | 1 | 1 | 1 |

One ordinary statement checked a schema and planned an empty result. Counting
statements would overstate scans. These counts are for a numeric table and
this DuckDB build, after construction and binding. EXPLAIN shows planned
scans, not measured I/O. The cluster row is a different calculation. Its
matrix matched the dense cross-product of grouped scores.

Requesting the exact same score twice in the dynamic block produced
**one row instruction and two reduction records**. Naming the result once
and returning the name twice computes it once. The R probe counts
submissions through `xtx_run_rows`, so it cannot see a native call from
the ordinary structured score adapter. A repeated
`exp(v) + 1` on a captured prediction produced just three nodes in total.
On the earlier draft two identical prepared scores also produced two
reductions. The new [public tests](../../../python/tests/test_public_rows.py)
and probe require one. This distinction matters. Giving a result two names
should not double its cost. Nor should writing a second formula for the same
quantity allow a compiler to reassociate floating-point arithmetic.

In Python, the block recorder keys outside arrays by identity. In R, input
numbering compares external values, including the sign of zero. Both protect
host calls and mutable external inputs from unrestricted reuse. Closed
functions declare their inputs. Exact instruction reuse is justified there.
The same output label may never refer to two different operations. Different
labels can refer to a single result. Python must return independently writable
arrays for the latter. Grouped keys are metadata and must stay first.

The [measurements](PERFORMANCE.md) also compare a single joint evaluation
against two calls to the same already bound function. Those calls repeat the
projection, arithmetic, dispatch and some validation. Their difference is
the practical price of splitting work. It cannot identify memory bandwidth
in isolation. A wide dense weighted product can take a separate BLAS pass
even inside a joint program.

## Which layer is still doing useful work?

| Responsibility in the draft | Real consequence of deleting it today | Replacement |
| --- | --- | --- |
| R named expressions and Python keyword callbacks | Later arguments lose access to earlier ones. There is no batch optimizer here. | Local assignments in an ordinary function. |
| Captured calls and reachability | Unused branches may run, throw, allocate or issue SQL. | Explicit output selection for numerical programs. Leave other control flow to the host. |
| Host calls, cached results and inspection | `solve`, indexing and a computed intermediate can separate stages. An explicit computation can return a mutable value. | Call the host between stages. Explain a bound program without running it. |
| Row compiler and primitive templates | Ordinary weighted products, projections and prepared estimators lose shared execution. | Keep these even if all capture disappears. |
| Deferred group lookups, counts and joined statistics | A grouped table can cross the database boundary or a column can be regrouped unnecessarily. | Carry the group key and column dependencies in the existing remote relation until explicitly requested. |
| Cluster meat | Materializing all scores can cost groups × coefficients. | Use the existing `by` and `then` for the supported sum and score products. |
| Compression | Polynomial moments over a grouped DuckDB table use a different algorithm with different rounding. | Explicit compression on eligible reductions only. Keep refusal cases, caps and precision warnings. |
| Fallback | Unsupported live operations lose ordinary R and NumPy behavior. | Compilation fails early on unsupported mathematics. A user can call the original function directly. Never retry a query already sent. |

The open block in [plan.c](https://github.com/vincentarelbundock/XtX/blob/77166d73/c/src/plan.c) schedules by dependency
depth, probes pending stage-one reductions and partitions by row count.
Later host calls are scheduled in dependency order with counts delayed.
This is not a general optimizer that retimes an entire fit. A solve is
a natural boundary. Equal row counts alone cannot prove row alignment on
different SQL sources. Check connection, source, filters and ordering
semantics before combining remote work.

## Three choices

1. **Keep a thin dynamic adapter.** Lowest migration cost. Still needs
   capture state, promises and name checking, array dispatch, symbolic
   shapes, partially evaluated nodes, preview and fallback. A wrapper
   around the same compiler does little to simplify these obligations.
2. **Rewrite the block as a function translator.** Works for the narrow
   numerical subset. Keeping host solves, nested outputs, explicit reads
   and compression forces a second interpreter. Python cannot reliably
   turn an arbitrary running context manager into an inspectable function.
   I would reject this approach.
3. **Remove the block as a programming model.** My choice. Have people
   write ordinary functions for the parts that run over rows. Carry the
   small results between them in host code. Concentrate database work in
   the existing relation and row renderers. Keep the ability to express
   a complete regression in one ordinary function, with explicit steps
   where data must cross the boundary.

An OLS example with heteroskedasticity and clustering already fits the
last approach. These are user functions, with no model-specific operation.

```r
moments <- function(X, y) list(G = crossprod(X), r = crossprod(X, y))
scores <- function(X, y, b) {
    e <- y - as.vector(X %*% b)
    list(g = crossprod(X, e), H = crossprod(X, X * (e * e)))
}
finish <- function(g) list(meat = crossprod(g))
fit <- function(X, y, group) {
    fixed <- list(y = y)
    m <- design_prepare(moments, X, fixed, coefficients = NULL)()
    b <- as.vector(solve(m$G, m$r))
    bind <- design_compile(scores, fixed = "y")
    hc <- bind(X, fixed)(b = b, outputs = "H")
    cr <- bind(X, fixed, by = group, then = finish)(b = b)
    list(b = b, hc = hc$H, cr = cr$meat)
}
```

I ran this exact function on a 100-row matrix, an in-memory factor
design and a DuckDB table. In the first two calls, `y` and `group` are
vectors. On DuckDB they are column names. All three matched QR and
explicit cross-products of residual scores within `2.2e-14` in absolute
error. The [Python counterpart](../validation/estimators.py) compiles
`moments` and `scores`, then binds the same score program with or
without a group and a final `meat` function. Its tests also run the
three keys for two-way clustering.

The three calls compute moments, the ungrouped meat and the clustered
meat. Keep the last two separate. Combining grouping keys can change
rounding, add extra rows or require another scan. The example uses normal
equations on full-rank data. A production estimator may need QR. The
[estimator checks](../validation/README.md) and [XtX.fit patch](../downstream/README.md)
show the same boundaries with real callers. Rebinding a large local design
has a cost. Share one validated snapshot across programs before making
this the universal replacement for exploratory blocks.

## How much of a rewrite is actually necessary?

The starting point in [plan.c](https://github.com/vincentarelbundock/XtX/blob/77166d73/c/src/plan.c) is unusually clear.
`xtx_plan` already has a fork. With no `state`, it reads a closed graph
and passes the ordered result IDs to `row_program`. With `state`, it
also has to account for host values, work completed, dependency depth,
sets of operations that can run together, partial consumption and counts.
The closed case is already sufficient for the example. Avoid putting
a second scheduler in a wrapper around it.

| Slice at `da3c1a3c` | Change after migration | Preserve |
| --- | --- | --- |
| [R fuse.R](https://github.com/vincentarelbundock/XtX/blob/77166d73/r/R/fuse.R), lines 178–221, and [Python _fuse.py](https://github.com/vincentarelbundock/XtX/blob/77166d73/python/src/XtX/_fuse.py), lines 171–194 | Drop the ordered loops, matching rules and argument walkers. Remove their overloads, examples and tests of the old syntax. | Keep ordinary sequential examples and checks of returned results. The loops are only about 70 lines in total. |
| [C plan.c](https://github.com/vincentarelbundock/XtX/blob/77166d73/c/src/plan.c), lines 381–429 | Keep the closed path. Drop stage probing, partitioning and marking escaped values when there is no open consumer. | Keep operand checks, reduction recognition, instruction limits, program encoding and result dependencies. |
| Same file, lines 430–505, and open-plan callers | Delete constant and count scheduling, dynamic steps and depth calculation together. Remove host packet decoders in the same change. | Preserve lazy group and count semantics in relations first. |
| R and Python graph and compression code | Move the small shared builder, symbolic metadata and validation out of the lifetime of an active scope. Delete the live node store, dispatch hooks and partial evaluation only at the end. | Compression eligibility, preview, explicit group keys, source identity, selected results and numeric fallback remain observable. |

A useful check on the proposed boundary is to build ordinary operations
and prepared functions without importing the dynamic scope in Python or
installing the R block evaluator. Their results and SQL should be
unchanged. Before deleting any fallback, collect one example that
actually crosses it. If that example needs arbitrary host evaluation,
split the computation at the concrete value and test the transfer size.

## Deletion sequence and acceptance tests

1. **Ordered calls.** Rewrite package examples and dependent users as
   ordinary assignments. Verify left-to-right exceptions, use of a prior
   variable, grouped computations and the documented SQL counts. Remove
   the named path, argument dependency helpers and callback signature
   checks together. No replacement wrapper. This is a public API decision.
2. **Numerical blocks.** Port each fit to a closed function with selected
   outputs. Move loops, decisions and solves outside. Keep an explicit
   dense reference. Require identical answer shapes or document score
   vector conversion, signed mixed Hessians, two predictors, extreme
   tails, trial steps and all rejection decisions. Compare whole fits,
   including initial binding and peak memory. A lower warm median alone
   cannot justify removing blocks.
3. **Remote grouped algebra.** Make the result of a relational aggregation
   available to a second aggregation or lookup before any host transfer.
   Reuse `by` and `then` for score products. Verify group ordering, missing
   keys, empty groups, repeated joins, counts, standardization and
   cancellation separately. Inspect actual SQL, physical plans and rows
   crossing the boundary. Keep the source and keys explicit. A general
   SQL text merger adds no value here.
4. **Compression and diagnostics.** Attach compression to the compiled
   program only after its moment analysis can express every supported
   use, including subsets of cell totals. Reject unsupported expressions
   before running anything. Separate plan inspection from measured
   execution. Check that preview sends no query and that analysis does
   not execute a statement twice. Record which of the existing golden
   plans are preserved, replaced or deliberately dropped.
5. **Delete the dynamic runtime in one pass.** Remove host node classes,
   capture state, adapters, decorators, residual execution, partial reads,
   count scheduling and open-plan branches. Drop `design_compute` and
   the old block-only inspection hooks. Keep the compact compiler, common
   result descriptors, local and SQL implementations. Recount reachable
   code, all public examples and the downstream patch before declaring
   success.

**Stop conditions.** Keep capture for a workload if its replacement
materializes a large matrix or group table, silently changes a result or
warning, replays a submitted statement, or requires a new model-specific
shortcut. For performance, quantify the cost and obtain a decision
before removing a substantially faster route. A hard ratio alone cannot
settle an accuracy trade-off.
