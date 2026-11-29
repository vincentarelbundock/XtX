#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Operations])
#metadata((title: "Operations")) <website-metadata>


#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

This page lists what works on a design matrix `D` (from `design_matrix()`), on columns and on groupings. The #link("recipes/algebra.html")[Algebra recipes] check each result against base R, and #link("benchmarks.html")[Benchmarks] times them. None of these forms the dense matrix, except `as.matrix()`.

= Base R functions

These base R functions work on a design matrix and give the result of base R on the dense matrix: bit for bit for the dense and sparse matrices, up to rounding for products and decompositions.

- *Dense and sparse matrices:* `as.matrix(D)`, the same matrix as `model.matrix()`; `as(D, "CsparseMatrix")`, the same as converting it (#link("reference/sparse.html")[`sparse`]).
- *Products:* `D %*% B`, `crossprod(D)`, `crossprod(D, w)` and the weighted `crossprod(D, w * D)`, as ordinary matrices (#link("reference/design_algebra.html")[`design_algebra`]).
- *Sums and means:* `colSums()`, `colMeans()`, `rowSums()`, `rowMeans()` and `rowsum()`. `colSums(D, group = g)` gives one row per group, as `rowsum()`; multiply by a vector first to weight the rows.
- *Arithmetic:* `c * D`, `D / k`, `D1 + D2` and `D1 - D2`, as a design (#link("reference/design_arithmetic.html")[`design_arithmetic`]).
- *Rows:* `D[i, ]`, a design of the selected rows (#link("reference/sub-.xtx_matrix.html")[`[`]).
- *QR:* `qr(D)`, with `qr.coef()`, `qr.fitted()`, `qr.resid()`, `qr.qty()`, `qr.qy()`, `qr.Q()`, `qr.R()` and `solve()`. Signs of `R` and `Q` can differ from `qr(as.matrix(D))`, and `qr.Q()` and `qr.qty()` return only the first `rank` columns or rows (#link("reference/design_qr.html")[`design_qr`]).
- *Columns:* arithmetic and comparisons, `exp()`, `log()`, `round()`, `lgamma()` and the other math functions, `is.na()`, the summaries `sum()`, `mean()`, `min()`, `max()`, `range()`, `any()` and `all()`, and `as.vector()`, `as.matrix()` and `as.data.frame()` (#link("reference/column_arithmetic.html")[`column_arithmetic`]).

Missing values follow R, also in a database: SQL `NULL` is `NA`, `NaN` stays `NaN`, and the summaries give `NA` where base R does.

= New functions

== Designs

- #link("reference/design_matrix.html")[`design_matrix()`]: a design from a formula and data, with the columns of `model.matrix()`. `design_matrix(D, nd)` or `design_matrix(fit, newdata = nd)` encodes new rows as the training rows were (same `poly()` basis, same factor levels); `design_matrix(fit, newdata = NULL)` prepares a specification to reuse for each batch.
- #link("reference/design_algebra.html")[`quadratic_diagonal(D, V)`]: the diagonal of `X V X'`, without the `n` by `n` product. With `V` the covariance of the coefficients, the variance of each fitted value; with `V = solve(crossprod(X))`, the leverages.
- #link("reference/design_patterns.html")[`design_patterns()`]: a design and a response compressed to sufficient statistics, one row per distinct pattern.
- #link("reference/design_parts.html")[`design_parts()`]: the terms, factor levels and contrasts of a fitted model, for building its design on new data.
- #link("reference/design_frame.html")[`design_frame()`]: a model frame without redundant copies, or the remote frame of a model.
- #link("reference/design_relation.html")[`design_relation()`]: the rows of a remote design and columns over them, as a SQL relation.

== Columns

A column holds one value per row: a numeric vector in memory, and remotely a `design_column`, a lazy SQL expression that nothing evaluates until a summary, a product or `as.vector()` asks for its values. An estimator written with columns and products runs unchanged on a data frame and on a database table: see #link("recipes/package-developers.html")[Estimators].

- #link("reference/design_column.html")[`design_column(D, "y")`]: a variable of the data as a column over the rows of `D`.
- #link("reference/column_arithmetic.html")[`col_ifelse()`, `col_pmin()`, `col_pmax()`]: the base R functions of the same names, which cannot dispatch on columns.
- #link("reference/column_arithmetic.html")[`col_sums()`]: several sums at once, in one query remotely.
- #link("reference/design_column.html")[`col_compute()`]: stores a remote column in a temporary table, or a permanent one with `name =`.

Remotely, columns of one design combine into one statement, also when they come from separate products; columns of two designs, or stored separately with `col_compute()`, do not. A column is valid while its connection is open. Its printout shows its dimensions and SQL without reading a row (see #link("recipes/package-developers.html#lazy-columns")[lazy columns]).

== Groupings

A grouping gives each row the number $1..G$ of its group, from one or more key variables, for fixed-effect and cluster computations.

- #link("reference/design_groups.html")[`design_groups(D, key)`]: the grouping of the rows of `D` by `key`, given by its values in memory and by a column name remotely. It is a list with `codes`, `G`, `levels` (the key values of each group, in code order), `n` and `design`.
- `group_sums(col, g)`: a $G times k$ matrix of the sums of one or several columns within each group, in one query remotely. `group_sums(1, g)` counts the rows.
- `group_crosstab(g1, g2, w)`: the sparse $G_1 times G_2$ matrix of the (weighted) number of rows in each pair of groups.
- `group_lookup(values, g)`: the column whose value in a row is that of its group. With `group_sums()`, it demeans by group: $tilde(y) = y - "group_lookup"("group_sums"(y, g) \/ n_g, g)$.
- `group_nested(g1, g2)`: whether each group of `g1` lies within one group of `g2`.

Results with one row per group are in code order: row `l` is `g$levels[l, ]`. A missing key (`NA`, `NaN`, SQL `NULL`) is an error, so select the rows with a key first (remotely `D[DBI::SQL("cl IS NOT NULL"), ]`). The #link("recipes/package-developers.html#the-within-transformation")[within transformation] is a worked example.

= Options

- `options(xtx.threads = )`: the threads for building the dense matrix, products, grouped sums and fixed-effect fits. An integer, `0` for all available threads, or a fraction of them; the default is half. See #link("recipes/algebra.html#threads")[Threads].
- `options(xtx.dedup = )`: computes once per distinct row and reuses the result, with row-wise results identical bit for bit: `"auto"` (default), `TRUE` or `FALSE`. See #link("recipes/algebra.html#repeated-rows")[Repeated rows].
