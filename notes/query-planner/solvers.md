# Reusable factorizations in design_fuse

**First experiment.** Batch compatible solves of one live matrix using a single host solve with several right-hand sides. This shares a factorization and retains the host's solver policy. Keep inverse projection, determinant sharing and automatic Cholesky substitution as separate experiments. No solver changes were made in this investigation.

## What runs today

Small in-memory probes with the working tree, one worker and single-threaded BLAS gave these results.

* R's `A <- crossprod(E)` followed by `solve(A,b)`, `solve(A,a)` and `solve(A)` recorded one Gram followed by two host calls and an inverse. `solve(A) %*% b` executed an inverse and a product. `diag(solve(A))` executed the inverse before subsetting. The R recorder forces the matrix for `determinant(A, logarithm=TRUE)`. It cannot share that determinant with a deferred solve yet.
* Python's `A = D.T @ D` followed by two `np.linalg.solve` calls, `np.linalg.inv(A)`, `np.linalg.slogdet(A)` and `np.diag(np.linalg.inv(A))` recorded one Gram and one inverse, with separate host calls for each solve, log determinant and diagonal. [The C planner](../../c/src/plan.c) recognizes the inverse opcode by name but has no general solver pass.
* On an XtX design of three columns built from mtcars, `qr.R(qr(D))` returned a 3 × 3 factor and left zero R graph nodes. In [Python](../../python/src/XtX/_qr.py) the factor object's response methods are eager. NumPy's raw QR and XtX's design QR have different contracts. Plain eager matrices need explicit graph capture before a planner can share work.

## Model the resource and its consumers

A factor belongs to a particular matrix value in one request. Key it by immutable producer and version, dtype, batch dimensions, decomposition, pivoting, scaling, rank tolerance, triangle and solver options. Begin with the same deferred producer only. Avoid equality scans of arbitrary arrays. Separate requests must respect mutations of previously returned values. A factor should own private storage and release it at its last consumer. Account for any surviving original matrix and copy costs. Keep factors private unless the user asks for their representation.

1. **Multiple solves.** Gather independent, ready solves of one finite real dense matrix with compatible defaults. Pack vector and matrix right-hand sides into columns, call the host once and restore each output's shape, names, dtype and ownership. Exclude broadcasting, custom methods, subclasses and unresolved dimensions to start. Avoid evaluating a later expression across an error or side-effect barrier. On a refused batch, execute the original calls in their original order. Multiple-RHS BLAS can change rounding. Measure the effect for both narrow and wide responses.
2. **Explicit factor reuse.** A private LU with pivots can serve subsequent compatible solves without concatenating all inputs. For a requested inverse, a full result still costs p² storage. The same LU can supply the determinant's sign from pivot parity and diagonal signs, and log absolute determinant from the diagonal. Preserve R's determinant object, logarithm attribute and sign, and NumPy's tuple conventions. Singular determinant evaluation can succeed where a solve fails. Retain independent condition and error checks. The current C host wrappers expose triangular solves and Cholesky. Sharing general LU requires host integration or corresponding new wrappers.
3. **Inverse demands.** An inverse column uses a unit right-hand side. Group distinct requested columns, then gather rows, restoring duplicates and ordering. A few requested rows can instead use transpose solves. A full diagonal can solve bounded blocks of identity columns and extract matched entries. This bounds temporary storage but ordinarily retains cubic work for dense matrices. Compare against the host's optimized inverse. For inverse actions and bilinear forms, preserve contraction order where possible and explicit vector versus matrix rank. R's `solve(diag(2)) %*% 1:2` yields 2 × 1, whereas `solve(diag(2), 1:2)` yields a vector. Even a solve against a unit vector can use a different numerical path.

## Design QR already avoids much of the cost

[The existing C implementation](../../c/src/chol.c) handles rank, pivots, shifting, extra passes and refinement. [R](../../r/R/qr.R) and [Python](../../python/src/XtX/_qr.py) also have dense fallbacks. Binding one design QR object already shares the factor between method calls. The common design path stores a compact representation and does not require an explicit Q for coefficients or fitted values. It is unsafe to assume that every design QR contains ordinary Householder reflectors.

Start by sharing a QR object only across matching design, tolerance and options. Share coefficient work for identical responses, then derive fitted values and residuals using the same kept columns and internal coefficient conventions. Dropped output coefficients can be NA or NaN, whereas fitting uses zero in dropped positions. Preserve centering, scaling and residual refinement. For columns of thin Q, use the existing qy operation on just those unit columns in the retained basis. For one selected column, R's `qr.qy(q,c(0,1,0))` matched `qr.Q(q)[,2]` exactly on the probe. Python's `q.qy` agreed with `q.Q()[:,1]` to 5.6e-17 on an 11 × 3 Gaussian design. Keep complete Q, pivot, rank-zero and base dispatch behavior separate. Never replace a requested QR with normal equations merely because a Gram exists.

## Prediction uncertainty without a square prediction matrix

For real positive-definite A = RᵀR and an m-row panel B, solve Z R = B, then take the row norms of Z. Their squares equal the diagonal of B A⁻¹ Bᵀ. The supplied standard-error expression is the unscaled square root of this diagonal. For a statistical standard error a dispersion or other covariance factor may also be needed.

* Start with an explicitly supplied compatible upper triangular factor. [Both](../../r/src/host.c) [hosts](../../python/src/XtX/_core.c) already expose xtx_dtrsm. Use right-side, upper, no-transpose, non-unit-diagonal solves on a private column-major row panel. NumPy's usual lower Cholesky requires the corresponding transpose. Preserve the panel for other readers before overwriting. Use a scaled norm when consistent with the requested overflow and underflow behavior.
* An 11 × 3 Gaussian probe with seed 947 gave a maximum absolute difference of 1.11e-16 between the squared row norms and the explicit inverse formula. The principal storage becomes a p × p factor, m × p scratch per worker and an n-vector. No full identity, n × p transformed design or n × n covariance is needed. A million-row covariance alone is 8 TB in double precision. Sparse factor-heavy designs can fill in under a triangular solve, so benchmark them separately.
* For the original inverse expression, first capture the diagonal before R forces the product to discover shape. A conservative intermediate experiment keeps the requested inverse algorithm, evaluating the two products with a bounded row panel and diagonal contraction. Separately test solving A against Bᵀ with the original solver policy. Cholesky substitution deserves an independent numerical contract.

## Where automatic substitution fails

A Gram is mathematically positive semidefinite for finite real inputs and nonnegative weights. Positive definiteness requires additional assumptions. Tiny positive shifts can round away. Signed weights can produce indefinite matrices. A triangular factor can be rectangular, pivoted or singular. Mathematical symmetry of an inverse does not ensure bitwise symmetry. Record structural guarantees separately from numerical checks, and discard them after mutation or opaque calls.

For `A = diag(1, 1e-18)` in mathematical notation, Cholesky succeeded and NumPy solved against [1, 0]. Default R solve rejected the matrix as computationally singular with reciprocal condition 1e-18. A successful factorization alone cannot authorize a change of algorithm. Test duplicate columns, near rank loss, tiny shifts, asymmetric inputs, nonfinite values, vector and multi-column outputs, warning order and mutated results.

## Evidence required before adoption

Use the same fixtures for both frontends. Assert actual factorization counts, peak live native storage and read order for standalone and combined consumers. Include inverse-only, solve-only, determinant-only, mixed, incompatible tolerances, early errors, existing full-result readers and ordinary calls outside a block. Compare timings against direct multi-RHS host calls and explicit QR object reuse, controlling BLAS and XtX workers separately. Check backward error, rank, pivots, names, aliasing and host errors before interpreting speedups. The probes here establish feasibility and semantic boundaries only.

## Stress test of the prediction formula

The [small SciPy and NumPy experiment](solver-check.py) uses a 127 × 5 matrix, computes its Gram, and solves with the lower Cholesky factor on 17-row blocks, including a short tail. For full-rank inputs the reference is the row norms of an orthonormal basis from reduced QR of X. This measures the unscaled standard deviation for the training rows. It is a numerical check, not a recommendation to change the solver used by the caller.

| Condition number of X | Blocked Cholesky max absolute error | Explicit inverse max absolute error |
|---:|---:|---:|
| 2.6 | 1.94e-16 | 1.94e-16 |
| 1.87e6 | 3.56e-5 | 3.80e-5 |
| 1.87e7 | 0.0103 | 0.00915 |
| 1.87e8 | Failed | 0.215 |
| 1.87e9 | 0.156 | Failed |

Both failed on the exactly duplicated column. These [observations](solver-check.csv) depend on rounding and the BLAS implementation. The successful Cholesky with a 0.156 error is a reason to preserve solver contracts. A successful factorization alone is insufficient evidence for replacing an inverse or a QR solve. For one million observations the avoided square output contains 10¹² doubles, or 8 TB in decimal units. This is a storage calculation, not a million-row allocation test.
