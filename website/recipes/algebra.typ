#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Algebra])
#metadata((title: "Algebra")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

A design behaves like the dense model matrix: each operation on it gives the result of the same operation on the matrix. This page lists those equivalents, for base R and for NumPy and pandas, then shows how to get a sparse matrix and how `XtX` handles repeated rows. The guides for #link("../r.html")[R] and #link("../python.html")[Python] explain the calls.

The examples use the data of the benchmarks: 200,000 rows with five numeric variables and two factors, of 10 and 5 levels, and the model `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2` (28 columns: an intercept, the five numeric variables, and 22 factor dummies and interactions). The benchmarks time R, on one thread, in a fresh R process each.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
library(Matrix)
set.seed(1)
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:10), n, TRUE)),  # 10 levels
    f2 = factor(sample(letters[1:5], n, TRUE)),            # 5 levels
    cl = sample(1:1000, n, TRUE))                          # 1,000 clusters
M <- model.matrix(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)
D <- design_matrix(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix
rng = np.random.default_rng(1)
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),  # 10 levels
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),                          # 5 levels
    "cl": rng.integers(1, 1001, n)})
D = model_matrix("~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d, materializer=XtX.FormulaicMaterializer)
X = np.asarray(D)
```
  ]
]

= Equivalents

Each operation on a design `D` gives the result of the code on the dense matrix: bit for bit for the matrices, columns and selections, up to floating point rounding for products, sums and decompositions.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
The dense matrix is `X <- model.matrix(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)`.

#table(
  columns: (auto, auto),
  align: (left, left),
  [*XtX*], [*Base R*],
  [`as.matrix(D)`], [`X`],
  [`as(D, "CsparseMatrix")`], [`as(X, "CsparseMatrix")`],
  [`D[i, ]`], [`X[i, , drop = FALSE]`],
  [`D[, j]`], [`X[, j, drop = FALSE]`],
  [`c * D; D / k; D1 + D2`], [`c * X; X / k; X1 + X2`],
  [`D %*% B`], [`X %*% B`],
  [`crossprod(D)`], [`crossprod(X)`],
  [`crossprod(D, y)`], [`crossprod(X, y)`],
  [`crossprod(D, weights = w)`], [`crossprod(X, w * X)`],
  [`colSums(D); rowMeans(D)`], [`colSums(X); rowMeans(X)`],
  [`design_statistic(D, "sum", by = g)`], [`rowsum(X, g)`],
  [`design_statistic(w * D, "sum", by = g)`], [`rowsum(w * X, g)`],
  [`design_fuse({ diag(D %*% V %*% t(D)) })`], [`rowSums((X %*% V) * X)`],
  [`design_fuse({ list(crossprod(D, w * D), crossprod(w * D, y), sum(w * y^2)) })`], [`list(xtwx = crossprod(X, w * X), xtwy = crossprod(X, w * y), ytwy = crossprod(y, w * y))`],
  [`design_finite(D)`], [`all(is.finite(X))`],
  [`qr(D)`], [`qr(X)`],
  [`with(D, log(y))`], [`log(d$y)`],
  [`within(D, x <- 0)`], [`X` for `transform(d, x = 0)`, coded as for `d`],
  [`g <- design_groups(D, d["cl"])`], [the n x G indicator matrix of `d$cl`],
  [`crossprod(g, D)`], [`rowsum(X, d$cl)`],
  [`g %*% v`], [`v[g$codes]`],
  [`crossprod(g1, g2)`], [`table(g1$codes, g2$codes)`, sparse],
)
  ]

  #calepin.elements.tab("Python")[
See #link("standard_errors.html")[Standard errors] for the block form of the prediction diagonal calculation. Eager evaluation can allocate a square matrix with one row per observation.

The dense matrix is `X = np.asarray(D)`, identical to formulaic's `model_matrix("y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d)`. `i` is a vector of row numbers, `s` one scale per row, `g` one group label per row and `w` one weight per row.

#table(
  columns: (auto, auto),
  align: (left, left),
  [*XtX*], [*NumPy and pandas*],
  [`np.asarray(D)`; `D.to_numpy()`], [`X`],
  [`D.to_formulaic()`], [`formulaic.model_matrix("y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d)`],
  [`D.model_spec.get_model_matrix(new)`], [`X` for `new`, coded as for `d`],
  [`D.model_spec.get_model_matrix(d.assign(x1=0))`], [`X` for `d.assign(x1=0)`, coded as for `d`],
  [`D[i]`], [`X[i]`],
  [`s * D; D / s`], [`s[:, None] * X; X / s[:, None]`],
  [`D @ B`], [`X @ B`],
  [`D.T @ y`], [`X.T @ y`],
  [`D.crossprod()`], [`X.T @ X`],
  [`D.crossprod(weights=w)`], [`X.T @ (w[:, None] * X)`],
  [`D.sum(); D.mean(axis=1)`], [`X.sum(0); X.mean(1)`],
  [`XtX.design_statistic(D, "sum", by=g)`], [`pd.DataFrame(X).groupby(g).sum()`],
  [`XtX.design_statistic(D, "sum", by=g, weights=w)`], [`pd.DataFrame(w[:, None] * X).groupby(g).sum()`],
  [`XtX.design_fuse(v=lambda: np.diag(D @ V @ D.T))["v"]`], [`((X @ V) * X).sum(1)`],
  [`D.crossprod(weights=w); D.T @ (w * y); (w * y**2).sum()`], [`X.T @ (w[:, None] * X); X.T @ (w * y); w @ y**2`],
  [`XtX.design_finite(D)`], [`np.isfinite(X).all()`],
  [`XtX.qr(D)`], [`np.linalg.qr(X)`],
  [`D.column("np.log(y)")`], [`np.log(d["y"])`],
  [`G = XtX.design_groups(D, "cl")`], [the n x G indicator matrix of `d["cl"]`],
  [`G.T @ D`], [`pd.DataFrame(X).groupby(d["cl"]).sum()`],
  [`G @ v`], [`v[G.codes - 1]`],
  [`G1.T @ G2`], [`pd.crosstab(k1, k2)`, SciPy sparse],
)
  ]
]

`qr(D)` (`XtX.qr(D)` in Python) never forms `X` or `Q`, so `qr.Q()` and `qr.qty()` (`q.Q()` and `q.qty()`) return only the first `rank` columns or rows, and the signs of the rows of `R` (and of the columns of `Q`) can differ from `qr(X)`; see #link("../reference/r/design_methods.html")[Base R methods]. To run any of these on a DuckDB table or on Parquet files, see #link("../out-of-core.html")[Out-of-core data].

= Sparse matrices

`as(D, "CsparseMatrix")` (`D.to_formulaic("sparse")` in Python) builds a sparse matrix without forming the dense one. It is identical to converting the dense model matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
dense_to_sparse <- function(M) as(as(as(M, "dMatrix"), "generalMatrix"), "CsparseMatrix")
a <- dense_to_sparse(M)
b <- as(D, "CsparseMatrix")
identical(a, b)
```
  ]

  #calepin.elements.tab("Python")[
```python
import scipy.sparse as sp
a = sp.csc_matrix(X)
b = D.to_formulaic("sparse")
(a != b).nnz == 0
```
  ]
]

`Matrix::sparse.model.matrix()` and `MatrixModels::model.Matrix()` are shown for reference: they have their own rules for contrasts and column names. This benchmark uses the mixed model of the #link("../performance.html#data")[Performance] page (28 columns, 200,000 rows) and checks that all four methods produce the same dimensions and entries. `XtX` builds the matrix from each row's non-zero entries, in time proportional to their number, so it never holds the dense matrix.

#bench("sparse")

= Repeated rows

When rows have identical predictor values, `XtX` can compute the result once per distinct row and reuse it for every matching row. Row-wise results stay identical bit for bit. This pays on combinations of designs, such as the Jacobians of comparisons, `s1 * D1 - s0 * D0`; designs built from a formula cost so little per row that they rarely need it. This is R only. The option `xtx.dedup` controls this: `"auto"` (default), `TRUE` (always) or `FALSE` (never).

The grouped timings below use `xtx.dedup = TRUE`. The default `"auto"` can leave this product ungrouped. Repeated rows are found once per design matrix and remembered, so the first call pays for the search. The first two timings include design construction. The cached timing reuses both the design and its groups. Here we compare predictions at two levels of a factor for three coefficient vectors. The pair of designs has 1,000 input patterns over 200,000 rows.

#bench("dedup")
