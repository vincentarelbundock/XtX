# Several right-hand sides in R

Use `gram_operator(X, weights = w)$mult(V)` for a single application of X'WX to a
matrix V. For repeated products, build a plan once and construct an operator
each time the weights or ridge penalty change. All directions share one
design, one vector of weights and one penalty. Calling the methods with a
vector returns a vector. An input matrix retains its columns, even for
one direction.

```r
library(XtX)
D <- design_matrix(~ wt * factor(cyl) + hp, mtcars)
plan <- design_prepare(D)
Y <- cbind(mpg = mtcars$mpg, time = mtcars$qsec)
w <- 1 + mtcars$am
op <- gram_operator(plan, weights = w, ridge = 0.5, rhs = w * Y)
B <- matrix(0, ncol(D), ncol(Y), dimnames = list(colnames(D), colnames(Y)))
residual <- op$transpose - op$mult(B)
direction <- op$precondition(residual)
```

* `rhs` has one row per observation. `op$transpose` is X' times that
  input. Supply the response weights explicitly, as above.
* `op$mult(B)` has one row per design column. It applies the weighted
  Gram plus the diagonal penalty to each column of B.
* `op$precondition(R)` uses the same factors for every column. Treat
  this as an approximate inverse. Check the residual in the original
  system to decide convergence.
* Use `design_eval(plan, rhs = Y)` when you only need X'Y.
  `design_eval()` and `row_kernel()` supply scores and curvature for
  iterative algorithms. Reuse the plan while the design remains fixed.

The [ridge regression example](ridge.R) solves several systems with
independent CG step sizes and stopping decisions. It drops converged
columns, handles a zero response and reuses a plan for two weight
vectors. The final comparison with a dense solve is for verification.

## Measurements

The [benchmark](benchmark.R) compares a batch of eight columns to eight
separate vector calls on 100,000 observations. Reported times are medians
of nine randomized repetitions on one pinned CPU with one XtX and BLAS
thread. Other tests were running on the shared host. Allocations are
R-visible bytes reported by bench, excluding the prepared inputs. They
measure cumulative allocation during the call, not peak process memory.

| Gram product | Batch ms | Loop ms | Speedup | Batch KiB | Loop KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense, 30 columns | 6.10 | 28.03 | 4.60× | 517 | 4,111 |
| Crossed factors, row products | 23.17 | 115.77 | 5.00× | 454 | 1,473 |
| Same design, cached moments | 0.27 | 0.39 | 1.44× | 188 | 657 |
| Additive factors, cached moments | 0.19 | 0.24 | 1.29× | 9 | 31 |

The two crossed designs use 3,000 coefficients. Dense panels use two
BLAS matrix products per panel. The structured row kernel expands each
row once. Cached operators reuse the coefficient map and local moments.
Some unsupported layouts fall back to ordinary products and can allocate
an observation-by-direction matrix. For very wide batches, pass subsets
of the directions to bound workspace.

[All results](results.csv) also include preconditioning and setup.
Setup compares building one operator with eight responses to rebuilding
it once per response, including column extraction. It does not measure
a pure Gram product. The largest absolute difference between batch and
loop results was 1.17e-10.
