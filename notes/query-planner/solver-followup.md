# Reusing one factorization in design_fuse

The C planner groups adjacent, independent, default two-argument solves of the same deferred matrix in one execution stage. R and Python pack the right-hand sides, call their existing host solver once, and restore separate vectors and matrices. There is no size cutoff. Distinct matrices, calls with options and dependent solves stay separate. Unsupported arrays, nonfinite values and unsuccessful batches take the original calls in order. A singular matrix can therefore cost an extra failed attempt.

## Measurements

With the modified packages installed, run from the repository root

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Rscript notes/query-planner/solver-batch.R
python notes/query-planner/solver-batch.py
```

The [R](solver-batch-r.csv) and [Python](solver-batch-python.csv) probes time the execution helper including finite checks, packing and splitting, excluding graph capture, planning and construction of the matrix. Each system uses four calls with one vector and three matrices. At order 768, four total columns took 40 → 13 ms in R and 36.23 → 9.19 ms in Python. With 25 columns the times were 36 → 11 and 38.90 → 10.24 ms. The largest relative solution difference was 8.28e-16 on these well-conditioned systems. At order 8 the four-column R case took 0.02 → 0.16 ms. The packed input and result cost extra memory proportional to the total number of RHS entries. Very wide responses and other BLAS implementations deserve separate measurement.

The shared golden plan, test_graph_solves.R and test_graph_solves.py check the planned step and host behavior. The C fuzz harness exercised 155 solve steps across 50,000 generated graphs.

## Decisions on adjacent opportunities

* Keep direct inverse requests separate. Selected inverse columns could use unit right-hand sides, but a dense inverse diagonal still needs all columns with that approach. Blocking reduces scratch space once a reusable factor is available. A determinant also needs the factor and pivot information, which a packed host solve does not expose.
* Avoid silently replacing an inverse product with a solve. For the NumPy example below, the solve returned [1.1, 0] and the inverse product's second component was about 8.85e-6. R also distinguishes the result dimensions of a matrix product and a solve with a vector.
* Preserve pivoted QR and its rank policy. In the R probe below, rank was two, the third coefficient was NA, and fitted plus residual reconstructed x within 4.3e-15. Reuse an explicit QR object for these consumers. See [the earlier probes](solvers.md) for selected Q columns and blocked triangular prediction.
* Mathematical positive definiteness alone does not preserve the host's error policy. The R diagonal example admits Cholesky, yet solve rejects a reciprocal condition estimate of 1e-18. Keep triangular and Cholesky shortcuts conditional on explicit factor semantics.

```python
import numpy as np
a = np.array([[1., 1.], [1., 1. + 1e-12]])
b = np.array([1.1, 1.1])
print(np.linalg.solve(a, b), np.linalg.inv(a) @ b)
```

```r
x <- 1:5
q <- qr(cbind(1, x, x))
print(q$rank)
print(qr.coef(q, x))
print(max(abs(qr.fitted(q, x) + qr.resid(q, x) - x)))
a <- diag(c(1, 1e-18))
print(chol(a))
try(solve(a))
```
