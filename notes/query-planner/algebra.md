# Algebraic transformations inside design_fuse

## Recommendation

First teach the planner **which output coordinates are needed from an existing contraction**. Keep its input order, contracted axis and host result type. Treat changing the association of a product or distributing a sum through it as a separate decision with a different numerical contract.

A compact representation needs a product with left and right operands, transpose flags, optional row weights, contracted extent and output axes. Each consumer requests coordinates or an operation on the product. Keep scalar reduction semantics on the consumer. For example, a trace requests matching coordinates, then sums them in the host's order and dtype. This allows several syntaxes to share one representation.

## What to try first

| Family | Lowering | Conditions and limits |
|---|---|---|
| Transposes | Carry transpose flags into a product. Cancel a double transpose when it restores the original object semantics. | Restrict to ordinary real matrices. Preserve the two axes, names and storage semantics. R double transpose of a vector creates a one-column matrix. A NumPy transpose on a batch may permute more than two axes. |
| Weighted Gram | Recognize a row scale on one operand of a self cross-product. | Require verified row alignment and a shared design. In NumPy a one-dimensional array can scale columns, even when a square shape hides the error. In R exclude unintended recycling. Preserve the host's operand validation. |
| Diagonal of a product | For each requested pair, contract the corresponding row and column over the original inner axis. For a rectangular matrix stop at the shorter output dimension. | Reuse an already needed full product. Avoid constructing the elementwise product solely to call a reduction. A change of summation implementation can still alter rounding. |
| Trace | Lower default trace of a two-dimensional Gram to an ordinary diagonal request followed by the host sum. | R sum(diag(crossprod(X))) already benefits from the diagonal rewrite. Python np.trace needs a frontend lowering. Handle offset, axis choice, dtype, out, missingness, and scalar shape explicitly or decline. Keep the p-vector when another consumer reads it. |
| Diagonal of (X V) Xᵀ | Preserve the left-associated contraction. Compute X V on each row block and dot each row with the matching row of X. | When X V is also live, read that intermediate. Otherwise check existing quadratic_diagonal eligibility. Verify shapes, finite V and numerical behavior, including asymmetric V. Avoid forming the n × n matrix. |
| Sum after elementwise arithmetic | Consume a row expression immediately in the existing sum reducer. | Returning a related prediction can use a separate store on the same expression. Preserve integer overflow, missingness, dtype and NumPy error modes. |

The first architecture change worth testing is a generic paired-coordinate contraction. A diagonal requests pairs (i, i), a selected entry one pair, and a diagonal of a product with a transposed design uses rows of both sides. A Gram specialization can still exploit compressed factors. The general rule belongs in the planner. Its implementation should retain the existing specialized kernels where available.

## Reassociation needs a policy

The following tiny examples were evaluated locally with NumPy float64 unless noted. The exact errors depend on BLAS and evaluation order. Each example distinguishes the mathematical identity from a promise of equivalent program behavior.

| Tempting transformation | Counterexample |
|---|---|
| Replace (XᵀX)b by Xᵀ(Xb) | For X = [[1e8, 1e8+1]] and b = [1e8+1, -1e8], the first returned about [1.26e7, 1.09e8], the second [0, 0]. All entries and results are finite. |
| Replace bᵀ(XᵀX)b by a sum of squares | With that X and b = [1, -1], the first gave 0 and the second 1. Signed weights would additionally require a weighted sum instead of a squared norm. |
| Replace sum(XᵀX) by the squared norm of row sums | X = [[1e8, -1e8+1]] gave 0 versus 1. |
| Move sum through Xb | X = [[1e308], [1e308]] and b = [0.1] gave about 2e307 versus infinity after summing the input column first. |
| Move row sums through X B | X = [[1e308, 1e308]] and B = [[1, -1], [1, -1]] gave NaN versus 0. |
| Replace inv(A) @ b by solve(A, b) | A = [[1e-310]] and b = [1e-310] gave infinity versus 1. R with A = diag(2) and b = c(1,2) returns a 2 × 1 matrix from solve(A) %*% b, a vector from solve(A,b). |
| Replace diag(A @ B) by sum(A * B.T, axis=1) | Two 2 × 2 int8 arrays filled with 10 gave [-56, -56] versus [200, 200] because NumPy promotes the sum. |

Range scans can prevent some exceptional results. They do not detect cancellation in general. A mathematically better result can legitimately differ from the user's expression. For now, keep the explicitly chosen evaluation order by default. Consider opt-in reassociation with a documented numerical contract if users want it. Inverse-to-solve may also change singularity diagnostics and host dispatch. Reject the transformation when the inverse is independently requested or already computed.

## Existing implementation and cost model

* [plan.c](../../c/src/plan.c) already recognizes transpose products, design scaling, Gram matrices and equivalent full or projected outputs. The inverse opcode is recorded but has no general inverse-to-solve rewrite there.
* [rows.c](../../c/src/rows.c) implements xtx_rows_gram_many, with numeric products available through xtx_tiles_product and xtx_tiles_many in [tiles.c](../../c/src/tiles.c). For matrix actions reuse the row product route of [R](../../r/R/gram_operator.R) and [Python](../../python/src/XtX/_gram_operator.py). Constructing a whole Python GramOperator can additionally build diagonal and preconditioning state that a single action never reads.
* [R quadratic_diagonal](../../r/R/algebra.R) and [Python quadratic_diagonal](../../python/src/XtX/_design.py) require finite square V. They include specialized paths. Differential tests must cover asymmetry, extreme scales and cancellation before replacing an ordinary matrix chain.
* A dense action with k directions can avoid storing p² values. Its main multiplications cost approximately 2npk multiply-adds versus np(p+1)/2 + p²k for a symmetric Gram and its application. Count all directions and consumers before deciding. If a full Gram is already needed, charge only the application for reuse. For a design with factors, estimate actual nonzero or cell work instead. A fixed width or row cutoff cannot decide this comparison reliably.

## Validation

Use the same golden plans for default R and NumPy syntax, with separate assertions for host-specific rank, names, aliasing and dtype. Include full and partial consumers in both orders, repeated requests after materialization, zero and singleton dimensions, rectangular inputs, scalar versus one-column operands, mixed integer and logical inputs, NaN, infinity, signed zero, and strict floating-point warnings. Compare selected coordinates with an ordinary product on small cases. Check the allocation bound on large cases. Benchmark planning and execution separately on unsupported chains, existing specialized paths, one and many directions, and one and many workers.
