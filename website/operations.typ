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

This page lists what works on a design matrix `D` (from `design_matrix()`), on columns and on groupings. The R package exports six functions; everything else is a method of a base R function. The tabs give the Python equivalents, where they exist; what is R only is listed in #link("#r-and-python")[R and Python]. The #link("recipes/algebra.html")[Algebra recipes] check each result against base R, and #link("benchmarks.html")[Benchmarks] times them. None of these forms the dense matrix, except `as.matrix()` (`np.asarray()` in Python).

= Designs

These give the result of base R on the dense matrix: bit for bit for the dense and sparse matrices and for selected columns, up to rounding for products and decompositions.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
as.matrix(D)                       # the dense matrix, identical to model.matrix()
as(D, "CsparseMatrix")             # the sparse matrix, identical to converting it
D[i, ]                             # a design of the selected rows
D[, j]                             # columns of the matrix, by number or name
D %*% B                            # X B
crossprod(D)                       # X'X, an ordinary matrix
crossprod(D, w)                    # X'w
crossprod(D, w * D)                # the weighted X'WX
colSums(D); colMeans(D)            # column sums and means
rowSums(D); rowMeans(D)            # row sums and means
c * D; D / k; D1 + D2; D1 - D2     # arithmetic: a design
within(D, x <- 0)                  # new values of variables, same set-up
qr(D)                              # QR decomposition, without forming X or Q
qr.coef(qr(D), y)                  # also qr.fitted(), qr.resid(), qr.qty(),
                                   #   qr.qy(), qr.Q(), qr.R(), solve()
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
np.asarray(D); D.to_numpy()        # the dense matrix, identical to formulaic's
D.to_formulaic()                   #   as formulaic's ModelMatrix (pandas,
D.to_formulaic("sparse")           #   polars, numpy or sparse output)
D @ B                              # X B
A @ D                              # A X
D.T @ Y                            # X'Y
D.crossprod()                      # X'X
D.crossprod(w)                     # the weighted X'WX
D.sum(); D.mean()                  # column sums and means
D.sum(weights=w)                   # weighted column sums
D.sum(axis=1); D.mean(axis=1)      # row sums and means
```
]
  ]
]

Signs of `R` and `Q` can differ from `qr(as.matrix(D))`, and `qr.Q()` and `qr.qty()` return only the first `rank` columns or rows. `within()` works in memory: an assignment to an input of a transformation, such as `x` in `ns(x, 3)`, computes the transformation again with the parameters of the training data, so `within(D, x <- 0) %*% beta` gives the predictions at `x = 0`.

Reference: #link("reference/sparse.html")[sparse], #link("reference/sub-.xtx_matrix.html")[selection], #link("reference/design_algebra.html")[design_algebra], #link("reference/design_arithmetic.html")[design_arithmetic], #link("reference/with.xtx_matrix.html")[within], #link("reference/design_qr.html")[design_qr].

= Columns

A column holds one value per row: a numeric vector in memory, and remotely a lazy SQL expression that nothing evaluates until a summary, a product or `as.vector()` asks for its values. `D %*% beta`, `rowSums(D)` and `quadratic_diagonal(D, V)` return one, and `with()` makes others from R expressions. An estimator written with columns and products runs unchanged on a data frame and on a database table: see #link("recipes/package-developers.html")[Estimators].

#calepin.chunk(eval: false)[
```r
with(D, y)                          # a variable of the data, as a column
with(D, ifelse(y > 0, log(y), NA))  # any R expression, SQL remotely,
with(D, pmin(r, 0) + pnorm(eta))    #   ifelse(), pmin(), pnorm() included
x + y; x * 2; x > 0                 # arithmetic and comparisons: a column
exp(x); log(x); round(x)            # math functions, also lgamma() and others
is.na(x)                            # NA and NaN, as in R
sum(x); mean(x); range(x)           # summaries, also min(), max(), any(), all()
as.vector(x); as.data.frame(x)      # read the values into R
with(D, x, compute = TRUE)          # store a remote column in a temp table
with(D, x, compute = "t")           #   or in a permanent one
```
]

Missing values follow R, also in a database: SQL `NULL` is `NA`, `NaN` stays `NaN`, and the summaries give `NA` where base R does. Remotely, an expression without a SQL translation (a function of yours) is evaluated in R, batch by batch, with a message. Columns of one design combine into one statement, also when they come from separate products; columns of two designs, or stored separately with `compute`, do not. A column is valid while its connection is open, and printing it shows its dimensions and SQL without reading a row (see #link("out-of-core.html#columns")[Columns]).

Reference: #link("reference/with.xtx_matrix.html")[with].

= Groupings

A grouping gives each row the number $1..G$ of its group, from one or more key variables, for fixed-effect and cluster computations. It is the $n times G$ indicator matrix of its groups, and the matrix operators work on it without forming that matrix.

#calepin.chunk(eval: false)[
```r
g <- design_groups(D, key)  # key: values in memory, a column name remotely
crossprod(g, x)             # G x k sums of a design or columns, by group
crossprod(w * g, x)         #   weighted
crossprod(g1, g2)           # sparse G1 x G2 row counts
g %*% values                # each row gets the value of its group
```
]

A grouping is a list with `codes`, `G`, `levels` (the key values of each group), `n` and `design`. Results with one row per group are in code order: row `l` is `g$levels[l, ]`. A missing key (`NA`, `NaN`, SQL `NULL`) is an error, so select the rows with a key first (remotely `D[DBI::SQL("cl IS NOT NULL"), ]`). The within transformation demeans a column by group: `y - g %*% design_statistic(y, "mean", by = g)` (see #link("recipes/package-developers.html#the-within-transformation")[the within transformation]).

Reference: #link("reference/design_groups.html")[design_groups], #link("reference/group_algebra.html")[group_algebra].

= Functions

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
design_matrix(y ~ x * f, d)                  # from a formula and data
design_matrix(D, nd)                         # new rows, coded as for training
design_matrix(fit, newdata = nd)             # the same, from a fitted model
spec <- design_matrix(fit, output = "plan")  # prepare once, reuse per batch
design_matrix(X)                             # a dense numeric matrix, as a design
design_groups(D, key)                        # a grouping of the rows
design_statistic(D, "sum", by = g)           # sums or means, by group, weighted
design_moments(D, y, w)                      # X'WX, X'Wy, y'Wy and tss in one pass
quadratic_diagonal(D, V)                     # diag(X V X'), e.g. leverages
design_finite(D)                             # are all entries finite?
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
xtx.design_matrix("y ~ x * f", d)            # from a formula and data (pandas, polars)
xtx.design_matrix(D, nd)                     # new rows, coded as for training
D.with_data(nd)                              #   the same
xtx.design_matrix(D.model_spec, nd)          # from formulaic's model spec, prepared once
xtx.design_matrix(X)                         # a dense numeric matrix, as a design
xtx.design_statistic(D, "sum", by=g, w=w)    # sums or means, by group, weighted
xtx.design_moments(D, y, w)                  # X'WX, X'Wy, y'Wy and tss in one pass
xtx.quadratic_diagonal(D, V)                 # diag(X V X'), e.g. leverages
xtx.design_finite(D)                         # are all entries finite?
```
]
  ]
]

`design_statistic()` takes the groups as a grouping, as a vector with one value per row (in memory) or as a column name (remotely), and gives one row per group, as `rowsum()`. To weight the sums, scale the design first: `design_statistic(w * D, "sum", by = g)`; for weighted means, pass the weights: `design_statistic(D, "mean", by = g, w = w)`.

In Python, `by` is one group label per row (an array, a pandas or polars Series), and the groups come in sorted order. The weights `w` apply to sums too: `"sum"` gives the sums of `w * x`, and `"mean"` the weighted means.

Reference: #link("reference/design_matrix.html")[design_matrix], #link("reference/design_groups.html")[design_groups], #link("reference/design_statistic.html")[design_statistic], #link("reference/design_moments.html")[design_moments], #link("reference/design_algebra.html")[quadratic_diagonal], #link("reference/design_finite.html")[design_finite].

= Options

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
options(xtx.threads = 4)     # threads for the dense matrix, products
                             #   and grouped sums:
                             #   an integer, 0 for all, or a fraction
                             #   of them; the default is half
options(xtx.dedup = "auto")  # once per distinct row: "auto", TRUE,
                             #   FALSE; results identical bit for bit
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
xtx.threads(4)               # threads for the dense matrix, products
                             #   and grouped sums:
                             #   an integer, 0 for all, or a fraction
                             #   of them; the default is half
xtx.threads()                # the number in use
```
]
  ]
]

`xtx.dedup` is R only. See #link("benchmarks.html#threads")[Threads] and #link("recipes/algebra.html#repeated-rows")[Repeated rows].

= R and Python

The Python package covers designs in memory and the operations in the Python tabs above. It has no remote designs (DuckDB, Parquet), no `qr()`, no sparse matrices (`D.to_formulaic("sparse")` forms the dense matrix first), no selection of rows or columns, no arithmetic on designs, no `within()`, no columns or `with()`, and no groupings: `design_statistic()` takes the group labels directly. It builds designs from formulas and formulaic model specs, not from fitted models.

Its reference is formulaic's `model_matrix()`, where the R package's is `stats::model.matrix()`. The two formula languages differ: column names, the default treatment of a numeric factor, `C()`, and the transformations available (formulaic has `bs()` and `cr()` where R has `splines::ns()`). The same formula need not give the same matrix in both languages.

Both packages compute products with the same C kernels, and split the work the same way for a given number of threads (see #link("architecture.html#shared-c-core")[Shared C core]).
