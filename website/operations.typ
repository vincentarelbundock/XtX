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

These give the result of base R on the dense matrix: bit for bit for the dense and sparse matrices, up to rounding for products and decompositions.

#calepin.chunk(eval: false)[
```r
as.matrix(D)                       # the dense matrix, identical to model.matrix()
as(D, "CsparseMatrix")             # the sparse matrix, identical to converting it
D %*% B                            # X B
crossprod(D)                       # X'X, an ordinary matrix
crossprod(D, w)                    # X'w
crossprod(D, w * D)                # the weighted X'WX
colSums(D); colMeans(D)            # column sums and means
design_statistic(D, "sum", by = g) # one row per group, as rowsum()
rowSums(D); rowMeans(D)            # row sums and means
c * D; D / k; D1 + D2; D1 - D2     # arithmetic: a design
D[i, ]                             # a design of the selected rows
qr(D)                              # QR decomposition, without forming X or Q
qr.coef(qr(D), y)                  # also qr.fitted(), qr.resid(), qr.qty(),
                                   #   qr.qy(), qr.Q(), qr.R(), solve()
```
]

Signs of `R` and `Q` can differ from `qr(as.matrix(D))`, and `qr.Q()` and `qr.qty()` return only the first `rank` columns or rows. To weight rows in sums, multiply by a vector first: `design_statistic(w * D, "sum", by = g)`. For weighted means, pass the weights: `design_statistic(D, "mean", by = g, w = w)`.

Reference: #link("reference/sparse.html")[sparse], #link("reference/design_algebra.html")[design_algebra], #link("reference/design_arithmetic.html")[design_arithmetic], #link("reference/design_statistic.html")[design_statistic], #link("reference/sub-.xtx_matrix.html")[row selection], #link("reference/design_qr.html")[design_qr].

Columns work with base R too:

#calepin.chunk(eval: false)[
```r
x + y; x * 2; x > 0             # arithmetic and comparisons: a column
exp(x); log(x); round(x)        # math functions, also lgamma() and others
is.na(x)                        # NA and NaN, as in R
sum(x); mean(x); range(x)       # summaries, also min(), max(), any(), all()
as.vector(x); as.data.frame(x)  # read the values into R
```
]

Missing values follow R, also in a database: SQL `NULL` is `NA`, `NaN` stays `NaN`, and the summaries give `NA` where base R does.

Reference: #link("reference/column_arithmetic.html")[column_arithmetic], #link("reference/design_column.html")[design_column].

= New functions

== Designs

#calepin.chunk(eval: false)[
```r
design_matrix(y ~ x * f, d)                 # from a formula and data
design_matrix(D, nd)                        # new rows, coded as for training
design_matrix(fit, newdata = nd)            # the same, from a fitted model
spec <- design_matrix(fit, output = "plan") # prepare once, reuse per batch
quadratic_diagonal(D, V)                    # diag(X V X'), e.g. leverages
design_patterns(D, y)                       # compress to sufficient statistics
design_parts(fit)                           # terms, levels and contrasts
design_frame(y ~ x, d)                      # a model frame, no extra copies
design_relation(D, cols)                    # remote rows and columns, as SQL
```
]

Reference: #link("reference/design_matrix.html")[design_matrix], #link("reference/design_algebra.html")[quadratic_diagonal], #link("reference/design_patterns.html")[design_patterns], #link("reference/design_parts.html")[design_parts], #link("reference/design_frame.html")[design_frame], #link("reference/design_relation.html")[design_relation].

== Columns

A column holds one value per row: a numeric vector in memory, and remotely a lazy SQL expression that nothing evaluates until a summary, a product or `as.vector()` asks for its values. An estimator written with columns and products runs unchanged on a data frame and on a database table: see #link("recipes/package-developers.html")[Estimators].

#calepin.chunk(eval: false)[
```r
design_column(D, "y")                  # a variable of the data, as a column
col_ifelse(test, yes, no)              # ifelse(), pmin() and pmax(),
col_pmin(a, b); col_pmax(a, b)         #   which cannot dispatch on columns
design_statistic(list(x, y, z), "sum") # several sums, one query remotely
col_compute(x)                         # store a remote column in a temp table
col_compute(x, name = "t")             #   or in a permanent one
```
]

Remotely, columns of one design combine into one statement, also when they come from separate products; columns of two designs, or stored separately with `col_compute()`, do not. A column is valid while its connection is open, and printing it shows its dimensions and SQL without reading a row (see #link("recipes/package-developers.html#lazy-columns")[lazy columns]).

Reference: #link("reference/design_column.html")[design_column], #link("reference/column_arithmetic.html")[column_arithmetic], #link("reference/design_statistic.html")[design_statistic].

== Groupings

A grouping gives each row the number $1..G$ of its group, from one or more key variables, for fixed-effect and cluster computations.

#calepin.chunk(eval: false)[
```r
g <- design_groups(D, key)                 # key: values in memory, a column name remotely
design_statistic(x, "sum", by = g)         # G x k sums within groups, one query remotely
design_statistic(x, "mean", by = g, w = w) # weighted means within groups
design_statistic(1, "sum", by = g)         # the number of rows in each group
group_crosstab(g1, g2, w)                  # sparse G1 x G2 (weighted) row counts
group_lookup(values, g)                    # each row gets the value of its group
group_nested(g1, g2)                       # is each group of g1 within one group of g2?
```
]

A grouping is a list with `codes`, `G`, `levels` (the key values of each group), `n` and `design`. Results with one row per group are in code order: row `l` is `g$levels[l, ]`. A missing key (`NA`, `NaN`, SQL `NULL`) is an error, so select the rows with a key first (remotely `D[DBI::SQL("cl IS NOT NULL"), ]`). With `design_statistic(y, "sum", by = g)`, `group_lookup()` demeans by group: $tilde(y) = y - "group_lookup"("design_statistic"(y, "sum", "by" = g) \/ n_g, g)$, as in the #link("recipes/package-developers.html#the-within-transformation")[within transformation].

Reference: #link("reference/design_groups.html")[design_groups], #link("reference/design_statistic.html")[design_statistic].

= Options

#calepin.chunk(eval: false)[
```r
options(xtx.threads = 4)     # threads for the dense matrix, products,
                             #   grouped sums and fixed-effect fits:
                             #   an integer, 0 for all, or a fraction
                             #   of them; the default is half
options(xtx.dedup = "auto")  # once per distinct row: "auto", TRUE,
                             #   FALSE; results identical bit for bit
```
]

See #link("recipes/algebra.html#threads")[Threads] and #link("recipes/algebra.html#repeated-rows")[Repeated rows].
