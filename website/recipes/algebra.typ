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

A design behaves like the dense model matrix: each operation on it gives the result of the same operation on the matrix. This page lists those equivalents, for base R and for NumPy and pandas, then shows how to get a sparse matrix and how `xtx` handles repeated rows. It goes with the #link("../operations.html")[Operations] page.

The examples use the eight rows below, small enough to check each result by eye. The benchmarks use other data: the 200,000 rows of the #link("../performance.html#code")[benchmark setup], on one thread, in a fresh R process each. Sparse matrices and repeated rows are R only.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(xtx)
library(Matrix)
d <- data.frame(
    y = c(0.3, -1.2, 0.8, 1.5, -0.4, 0.9, -2.1, 0.2),
    x = c(-1.5, 0.2, 1.1, -0.3, 2.0, 0.7, -0.9, 1.4),
    f = factor(c("a", "b", "c", "a", "b", "c", "a", "b")),
    cl = c(1, 1, 2, 2, 3, 3, 4, 4))
M <- model.matrix(y ~ x * f, d)
D <- design_matrix(y ~ x * f, d)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import xtx
d = pd.DataFrame({
    "y": [0.3, -1.2, 0.8, 1.5, -0.4, 0.9, -2.1, 0.2],
    "x": [-1.5, 0.2, 1.1, -0.3, 2.0, 0.7, -0.9, 1.4],
    "f": ["a", "b", "c", "a", "b", "c", "a", "b"],
    "cl": [1, 1, 2, 2, 3, 3, 4, 4]})
D = xtx.design_matrix("y ~ x * f", d)
X = np.asarray(D)
```
  ]
]

= Equivalents

Each operation on a design `D` gives the result of the code on the dense matrix: bit for bit for the matrices, columns and selections, up to floating point rounding for products, sums and decompositions.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
The dense matrix is `X <- model.matrix(y ~ x * f, d)`.

#table(
  columns: (auto, auto),
  align: (left, left),
  [*xtx*], [*Base R*],
  [`as.matrix(D)`], [`X`],
  [`as(D, "CsparseMatrix")`], [`as(X, "CsparseMatrix")`],
  [`D[i, ]`], [`X[i, , drop = FALSE]`],
  [`D[, j]`], [`X[, j, drop = FALSE]`],
  [`c * D; D / k; D1 + D2`], [`c * X; X / k; X1 + X2`],
  [`D %*% B`], [`X %*% B`],
  [`crossprod(D)`], [`crossprod(X)`],
  [`crossprod(D, y)`], [`crossprod(X, y)`],
  [`crossprod(D, w * D)`], [`crossprod(X, w * X)`],
  [`colSums(D); rowMeans(D)`], [`colSums(X); rowMeans(X)`],
  [`design_statistic(D, "sum", by = g)`], [`rowsum(X, g)`],
  [`design_statistic(w * D, "sum", by = g)`], [`rowsum(w * X, g)`],
  [`quadratic_diagonal(D, V)`], [`rowSums((X %*% V) * X)`],
  [`design_moments(D, y, w)`], [`crossprod(X, w * X); crossprod(X, w * y); sum(w * y^2)`],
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
The dense matrix is `X = np.asarray(D)`, identical to formulaic's `model_matrix("y ~ x * f", d)`. `g` is one group label per row and `w` one weight per row.

#table(
  columns: (auto, auto),
  align: (left, left),
  [*xtx*], [*NumPy and pandas*],
  [`np.asarray(D)`; `D.to_numpy()`], [`X`],
  [`D.to_formulaic()`], [`formulaic.model_matrix("y ~ x * f", d)`],
  [`D.with_data(new)`], [`X` for `new`, coded as for `d`],
  [`D @ B`], [`X @ B`],
  [`D.T @ y`], [`X.T @ y`],
  [`D.crossprod()`], [`X.T @ X`],
  [`D.crossprod(w)`], [`X.T @ (w[:, None] * X)`],
  [`D.sum(); D.mean(axis=1)`], [`X.sum(0); X.mean(1)`],
  [`xtx.design_statistic(D, "sum", by=g)`], [`pd.DataFrame(X).groupby(g).sum()`],
  [`xtx.design_statistic(D, "sum", by=g, w=w)`], [`pd.DataFrame(w[:, None] * X).groupby(g).sum()`],
  [`xtx.quadratic_diagonal(D, V)`], [`((X @ V) * X).sum(1)`],
  [`xtx.design_finite(D)`], [`np.isfinite(X).all()`],
)
  ]
]

`qr(D)` never forms `X` or `Q`, so `qr.Q()` and `qr.qty()` return only the first `rank` columns or rows, and the signs of the rows of `R` (and of the columns of `Q`) can differ from `qr(X)`; see #link("../reference/design_qr.html")[`design_qr`]. To run any of these on a DuckDB table or on Parquet files, see #link("../out-of-core.html")[Out-of-core data].

= Sparse matrices

`as(D, "CsparseMatrix")` builds a sparse matrix without forming the dense one. It is identical to converting the dense model matrix.

```r
dense_to_sparse <- function(M) as(as(as(M, "dMatrix"), "generalMatrix"), "CsparseMatrix")
a <- dense_to_sparse(M)
b <- as(D, "CsparseMatrix")
identical(a, b)
```

`Matrix::sparse.model.matrix()` and `MatrixModels::model.Matrix()` are shown for reference: they have their own rules for contrasts and column names. This benchmark uses the model with factors of the #link("../performance.html#models")[Performance] page (119 columns) and checks that all four methods produce the same dimensions and entries. On this model, `Matrix` and `MatrixModels` build the sparse matrix faster than `xtx`, whose advantage is in computing without any matrix.

#bench("sparse")

= Repeated rows

When rows have identical predictor values, `xtx` can compute the result once per distinct row and reuse it for every matching row. Row-wise results stay identical bit for bit. This pays on combinations of designs, such as the Jacobians of comparisons, `s1 * D1 - s0 * D0`; designs built from a formula cost so little per row that they rarely need it. The option `xtx.dedup` controls this: `"auto"` (default), `TRUE` (always) or `FALSE` (never).

Repeated rows are found once per design matrix and remembered, so the first call pays for the search. The first two timings include design construction. The cached timing reuses both the design and its groups. Here, the quadratic form of `D1 - D0`, the difference of two designs with a factor set to two levels, has 1,000 patterns over 200,000 rows.

#bench("dedup")
