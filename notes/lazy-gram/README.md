# One-off and repeated Gram products

Use the raw design for a single multiplication. Both vectors and matrices
of directions are supported.

```r
library(XtX)
X <- design_matrix(~ wt * factor(cyl), mtcars)
w <- 1 + mtcars$am
v <- seq_len(ncol(X))
one <- gram_operator(X, w)$mult(v)
```

When the operator will be reused, prepare the design first. The plan
can also be reused when weights change.

```r
P <- design_prepare(X)
A <- gram_operator(P, w)
stopifnot(isTRUE(all.equal(A$mult(v), one)))
B <- A$mult(cbind(v, -v))
A2 <- gram_operator(P, w + 1)
```

With a raw input and no right-hand side, multiplication uses the direct
row kernel until an operation requests the diagonal, preconditioner
or layout information. That request builds the state
once, including the full design validation. Prepared inputs and calls
with `rhs` build it immediately. There is no multiplication counter or
switch based on dimensions. Negative weights are supported for multiplication
and diagonal extraction. They disable preconditioning.

The operator is now an environment. Use named access with `$` or `[[`.
Converting it to a list forces the delayed fields. Code using the former
development export `gram_mult(X, v, w)` can use `gram_operator(X, w)$mult(v)`.

## Measurements

[Script](benchmark.R) and [results](results.csv). Each timing is the
median of 31 interleaved repetitions in milliseconds with a single
thread and a prebuilt design. The [previous wrapper](legacy.R) runs
against the same installed native kernels. The script checks agreement
with the reference before timing each shape.

- `direct` uses the previous wrapper.
- `lazy` includes operator creation from X and multiplication.
- `prepared` builds a new operator from a warm plan and multiplies once.
- `reuse` multiplies with an already constructed operator.

The last two columns of timings serve different workloads. Preparing a
design does not guarantee a faster single call. A prepared factor design
may use cached moments or a sparse Gram. Dense designs still read rows.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 4 Rscript benchmark.R
```
