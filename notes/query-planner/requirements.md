# Backward requirements for matrix results

**Next trial.** Teach the shared planner how indexing selects a rectangle of a Gram matrix. Both hosts already expose the necessary selected-column C kernel. Treat trace as a sum over the already-supported diagonal. This improves ordinary syntax inside a block while keeping user-visible indexing in the host.

## What exists

* [schedule](../../c/src/plan.c) walks backward from requested nodes. Its `full` flag distinguishes a diagonal reader from all other readers. It borrows the Gram operands for this request only, before stage assignment. `plan_copies` can reuse an equivalent full Gram or earlier diagonal. `gram` already recognizes more weighted forms than the diagonal rewrite, with extra validation requirements for scaling.
* [R](../../r/R/graph.R) records deferred `[` calls, including missing indices. [Python](../../python/src/XtX/_graph.py) records `operator.getitem`. [Python lowering](../../python/src/XtX/_plan.py) currently recognizes the special case of adding a singleton axis. These are natural places to classify safe indexing without running arbitrary host code.
* [xtx_rows_gram_sel](../../c/include/xtx_core.h) supports a rectangular block, arbitrary ordered and repeated zero-based columns, optional weights and groups. [R xtx_gram_sel](../../r/R/algebra.R) and [Python _gram_sel](../../python/src/XtX/_algebra.py) already bridge it. The general subset wrappers can choose to form a full parent via `xtx_gram_select` in [rows.c](../../c/src/rows.c), using `16 * na * nb <= pp`. A trial intended to guarantee bounded output allocation should invoke the selected kernel directly and compare against both existing routes. The row kernel still needs scratch for the parent design.

## A minimal representation

Store a demand per live producer as **none**, **full**, or a list of reader requests. A request identifies the reader, a pattern and axis selectors. Start with two patterns.

| Pattern | Coordinates | Examples |
|---|---|---|
| Rectangle | Cartesian product of row and column positions | All rows and one column, one cell, a submatrix |
| Paired | Corresponding row and column positions | Main diagonal, later paired indexing |

Keep `all` and the main diagonal symbolic. Store explicit positions once in a validated selector pool, with offsets and lengths checked before use. A host-side gather map restores duplicates, ordering, dropped axes, names and scalar versus array conventions. Avoid allocating a mask the size of the source matrix. A matrix action changes the calculation at every output cell and needs a separate algebraic rule.

Walk live readers in reverse topological order. Requested matrices and opaque readers demand full values. Completed results are read as stored. Otherwise append each requirement to its producer. Full dominates. Preserve distinct requests unless they have an exact, cheap union. Two column requests with the same rows can union their columns. Equal requests share computation. A rectangle covering a requested cell can supply that cell. Two unrelated singleton entries should never silently expand to a Cartesian product of all rows and columns. If merging would be expensive, keep separate readers. Resolve all requests before choosing a kernel, and recompute liveness after redirection. A failed optimization must retry the original graph with its dependencies intact.

## Why the rules work

For `G = X' W Y` with diagonal weights, entry `G[i,j]` uses only `X[,i]`, the weights and `Y[,j]`. Thus `G[I,J] = X[,I]' W Y[,J]` with both inputs retained as matrices. This also covers unweighted self products. For `G[,j]` the output takes p values instead of p² and dense arithmetic falls from order np² to np. For `G[i,j]` the dot product takes n multiplications up to weighting, though decoding and validating a structured design can cost more. For a row block of a self product with all columns requested, pass an explicit right selector. In the C API a null right design and null right selector mean a symmetric product on the left selection.

For transpose, swap the requested axes and restore orientation. For a matrix product `A B`, a requested rectangle needs all inner positions of the indicated rows of A and columns of B. Diagonal entries need corresponding dot products only. A diagonal of a nonsymmetric product requires a paired kernel or a supported factorization. Taking a rectangle spanning all diagonal indices would reconstruct the full product.

For `sum(diag(G))`, keep the existing host sum initially. It has the same order-np dense arithmetic as a direct trace and only p intermediate values. Replacing it with a flat sum of squared entries changes accumulation order, missing values and possibly overflow. If the diagonal itself is also requested, compute it once. If G feeds a solve as well, retain G and extract the diagonal.

## Eligibility and validation

Start with plain in-memory designs, a known matrix shape, constant valid scalar indices or full axes, and ordinary host arguments. Extend to constant vectors after validating the gather maps. R indexes are one-based and two vectors describe a rectangle. Two integer arrays in NumPy generally describe broadcast pairs. Defer negative, logical, missing, out-of-range, named, mutable, dynamic or class-dispatched selectors until their host semantics are represented. Preserve weight validation, warning behavior, nonfinite handling and the independence of returned results. Avoid moving an error to the recording of an unused expression. For a computed or mutated Gram, never reconstruct from design inputs.

Add shared plan fixtures for selected-only, selected plus full, selected plus solve, two overlapping columns, and diagonal plus column. Check host shapes, labels, duplicate positions, offsets and selector errors against eager execution. Include empty and singleton shapes, signed weights, integer and logical inputs, NaN and extreme values, factors, cancellation, one and many workers, and later requests after materialization. Assert that selected-only plans never allocate the full Gram. Compare elapsed time, planner overhead and peak memory with eager slicing, current subset dispatch and direct selected products. Keep broad selections and mixed consumers under investigation until measured.

This is an implementation proposal based on source inspection. No additional benchmark measurements are claimed here.
