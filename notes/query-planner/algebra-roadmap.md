# Extending design_fuse with ordinary algebra

## Recommendation

Add a small vocabulary for **which parts of a result are needed** and **which row values must be returned**. Reuse existing kernels. Keep changes that reassociate floating-point products separate. The first two features can remove square allocations and repeated work without asking a cost model to pick an evaluation order.

The probes below used the in-memory working tree. The listed extensions are proposals.

## What the frontends see

| Request | Current behavior | Next step |
|---|---|---|
| R `diag(crossprod(D))` or Python `np.diag(D.T @ D)` with an XtX design | Projects the main diagonal. A compatible response product can share its pass. | Use as the reference behavior. |
| `sum(diag(G))` | Computes only the diagonal for supported Grams. The host sums the vector. | Lower ordinary NumPy trace with supported defaults to the same operations. Preserve reduction type and order. |
| `G[, j]`, `G[i, j]`, `G[:, j]` | Indexing is captured, but a full Gram reaches the host. | Propagate a validated rectangular or paired selection. |
| `diag(crossprod(D, w * D))` | A full product can survive even though explicit weights already work. | Use the existing weighted-product recognizer after validating row scaling. |
| `diag(D %*% V %*% t(D))` | R can force the square result while finding its dimensions. | Capture the diagonal before asking for dimensions. Retain the order of the two products. |
| Plain matrix or ndarray operands | Evaluation can finish before a graph node exists. | Use an XtX design to opt into the kernels. Preserve eager semantics for ordinary objects. |

See the [R experiments](r-syntax.md) and [NumPy experiments](python-syntax.md) for dispatch differences, including indexing, transposes, method calls and explicit input nodes. Equivalent algebra can arrive via different dispatch paths.

## Three changes to prototype in order

1. **Record without forcing.** Separate shape metadata from evaluation. Normalize only verified front-end calls. A transpose is an axis flag on a real product. A weight is a row scale only when shape, type and broadcasting prove it. Preserve the source graph and original operation for retries. A stored value from a previous request takes priority.
2. **Propagate indices before picking kernels.** Represent full, Cartesian and paired coordinates. A column is all rows crossed with one column. A single entry is a one-by-one rectangle. A diagonal pairs equal row and column indices. Walk all readers before simplifying, including readers outside the return list. Restore names, rank, ordering and duplicates in the host. Prototype selected Grams with the existing `xtx_rows_gram_sel` kernel. Test that the higher-level subset path cannot quietly allocate the parent matrix. See [requirements](requirements.md).
3. **Give row expressions output destinations.** A bytecode register can have internal readers, a destination or both. Start in the existing weighted Gram and response pass, which already supports structured designs. Expose a register only if the caller needs it or another stage will read it. Keep the existing direct prediction path and specialized factor kernels. See [forward fusion](forward.md).

In the five-output logistic example, bind the information matrix once and derive its diagonal from that same node. The current blocker for a single traversal is returning the fitted probabilities. Today the weighted pass can consume the probability register internally but cannot also return it. A successful prototype should write that register to its final vector, use it in the score, information and loss, and extract the diagonal from the completed information matrix. It should allocate no full-length predictor or weights unless separately requested. Verify reads, stores and retries in both languages.

## What should stay conditional

Applying a matrix to a vector and summing a matrix are computations on its values. They are different from selecting coordinates. For example, a direct Gram action can avoid a square allocation, but the rounded Gram may give a different result. With one row `X = [10^8, 10^8 + 1]` and `b = [1, -1]`, the observed quadratic form using the rounded Gram is 0 and the squared norm of the prediction is 1. A finiteness gate alone cannot make that rewrite transparent. A solve rewrite may also change shape, errors and conditioning. See [algebra and counterexamples](algebra.md).

Require golden plans plus host-specific numerical, shape, aliasing and error tests. Verify the full-plus-partial case, failed projections, completed values and supported defaults before timing. Run the [regression sweep](guard/README.md) for every prototype. Prefer proving that preparation or an output disappears to fitting a new dimension threshold.

## Sharing a factorization

A factorization can serve multiple ready consumers of the same immutable matrix during a request. Start with compatible simultaneous solves using one host call and multiple right-hand sides. Keep explicit QR objects and factors available to eligible consumers without expanding Q. The prediction example is a good first trial for an explicitly supplied triangular factor. See the [solver investigation and conditioning experiment](solvers.md).
