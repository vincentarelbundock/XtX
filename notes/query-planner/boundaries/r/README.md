# R execution boundaries in design_fuse()

These observations concern in-memory braced blocks, ordinary R matrices and XtX designs. The regression cases are in `r/inst/tinytest/test_graph_boundaries.R`. They complement the existing plain-matrix, selection, reuse and block-value suites.

## Reassignment and liveness (51ks)

The graph stores values or links to earlier operations. Rebinding `g` does not redirect consumers created before that statement. In `g <- g + alias`, both operands refer to the bindings evaluated on the right side. Keeping an alias or returning an earlier intermediate keeps that result live.

Only requested operations and their dependencies need to run. A discarded deferred square root of a negative matrix can produce no warning. A discarded deferred solve can produce no singularity error. The tests inspect the negative stages of those operations. Explicit calls to `warning()` and `stop()` still execute when reached. Errors while evaluating arguments or validating a call can also occur during capture. To require a calculation or check before proceeding, use `design_compute()` at the point where its warnings or errors should occur. Do not rely on the evaluation order of independent deferred numerical operations.

## Branches, effects and retries (syze)

Conditions and loop sequences require concrete values. Short-circuited operands and untaken branches stay unevaluated. A helper that inspects its call, for example with `substitute()`, runs outside capture and receives concrete operands. A supported helper can continue recording operations. Its ordinary effects occur when R evaluates those statements. Explicit computation caches the result, so another request for the same node need not repeat its numerical warnings. A failed call has no completed value to cache.

The tests use an event log to check branch, loop and helper order. A recorded positive but out-of-range linear selector triggers the selection plan and then ordinary indexing, which returns NA. The two-dimensional variant errors. Both evaluate the stateful selector once. Independent diagonal and response products on either side of a forcing call still share a panel.

An opaque call can suspend capture for its entire argument expression. Request a plan inside the block before passing it to an opaque function. For example, use `plan <- design_explain(g)` followed by `print(plan)`. In the tested build, `print(design_explain(g))` reports that explain requires an active block. This is a remaining limitation.

When rewriting a call head into an adapter argument, the implementation now asks R for a function by name. A local numeric `t`, `crossprod`, `%*%`, `get` or `diag` can still be read as data without hiding the corresponding function. Qualified heads and actual function overrides keep their own lookup paths.

## Aliases and partial assignment (6n7q)

Ordinary R replacement preserves prior aliases by copy-on-modify. The tests change a selector and a weight vector after capture, then request both earlier and later products. They also edit an explicitly computed matrix and a deferred result while retaining the original alias. The graph keeps the old value for earlier consumers. No eager input snapshot or mutation invalidation policy was added.

These results do not extend to writes through external pointers, environments, shared-memory mappings or foreign code that modifies buffers in place. Keep such inputs unchanged while a block is active. For a reference-backed input, take a real copy before the block or finish the dependent computation before mutating the source. NumPy view writes follow a different memory model.

## Copy cost

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 14 Rscript alias.R` against the installed R build with microbenchmark available. Change the CPU number as needed. The script verifies eager equivalence and reports median microseconds over 51 randomized rounds and Rprofmem-visible bytes per call over 10 additional executions. Small allocations served from existing pages and native scratch may be absent.

For a 32768 × 32 input the alias case took 2723 μs and allocated 8800 visible bytes. Editing the cached Gram result took 2932 μs and allocated 17040 bytes. The increase was exactly one 32 × 32 result allocation. Editing an input through ordinary R replacement allocated one input-sized array in both eager and captured execution. Both computed two products and took 5584 and 7259 μs respectively. The data give no reason to add a defensive copy for every captured input.
