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

This page lists what works on a design matrix `D`. The sections with R and Python code in tabs cover what both packages do: building a design, multiplying it, summarizing it, choosing the number of threads, selecting and scaling rows, the QR decomposition and groupings. The sections after "R only" cover what Python lacks: column selection and arithmetic between designs, fitted models, columns, repeated-row compression and out-of-core data. The last section explains how the two packages differ.

None of these operations forms the dense matrix, except `as.matrix()` in R and `np.asarray()` in Python. The #link("recipes/algebra.html")[Algebra recipes] check each result against base R, and #link("performance.html")[Performance] times them.

= Building a design

A design is built from a formula and a data frame. New data are coded as the training data were: the same columns, factor levels, contrasts and parameters of transformations such as `poly()`. For many batches of new data, prepare the coding once and reuse it.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D <- design_matrix(y ~ x * f, d)             # from a formula and data
design_matrix(D, nd)                         # new rows, coded as for training
spec <- design_matrix(D, output = "plan")    # prepare once,
design_matrix(spec, nd)                      #   reuse per batch
design_matrix(X)                             # a dense numeric matrix, as a design
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
D = XtX.design_matrix("y ~ x * f", d)        # from a formula and data (pandas, polars)
XtX.design_matrix(D, nd)                     # new rows, coded as for training
D.with_data(nd)                              #   the same
XtX.design_matrix(D.model_spec, nd)          # formulaic's model spec, prepared once
XtX.design_matrix(X)                         # a dense numeric matrix, as a design
```
]
  ]
]

The dense matrix is identical, bit for bit, to the one of `model.matrix()` in R and of formulaic's `model_matrix()` in Python:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
as.matrix(D)                       # the dense matrix, identical to model.matrix()
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
np.asarray(D); D.to_numpy()        # the dense matrix, identical to formulaic's
D.to_formulaic()                   # formulaic's ModelMatrix, with its dtypes and
D.to_formulaic("sparse")           #   model spec (pandas, polars, numpy or sparse)
```
]
  ]
]

Reference: #link("reference/r/design_matrix.html")[design_matrix].

= Products and sums

Products and sums with a design are computed from the factor codes and numeric variables, without the dense matrix. They agree with the dense computation up to floating point rounding.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D %*% B                            # X B
crossprod(D)                       # X'X, an ordinary matrix
crossprod(D, w)                    # X'w
crossprod(D, w * D)                # the weighted X'WX
colSums(D); colMeans(D)            # column sums and means
rowSums(D); rowMeans(D)            # row sums and means
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
D @ B                              # X B
A @ D                              # A X
D.crossprod()                      # X'X
D.T @ Y                            # X'Y
D.crossprod(w)                     # the weighted X'WX
D.sum(); D.mean()                  # column sums and means
D.sum(weights=w)                   # weighted column sums
D.sum(axis=1); D.mean(axis=1)      # row sums and means
```
]
  ]
]

Reference: #link("reference/r/design_methods.html")[Base R methods].

= Summaries

Four functions compute what estimators need most often: sums and means by group, the moments of a least squares problem in one pass, the variance of each prediction, and a check that every entry is finite.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
design_statistic(D, "sum", by = g)           # sums or means, by group
design_statistic(D, "sum", by = g, w = w)    #   weighted sums
design_statistic(D, "mean", by = g, w = w)   #   weighted means
design_moments(D, y, w)                      # X'WX, X'Wy, y'Wy and tss in one pass
quadratic_diagonal(D, V)                     # diag(X V X'), e.g. leverages
design_finite(D)                             # are all entries finite?
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
XtX.design_statistic(D, "sum", by=g)         # sums or means, by group
XtX.design_statistic(D, "sum", by=g, w=w)    #   weighted sums
XtX.design_statistic(D, "mean", by=g, w=w)   #   weighted means
XtX.design_moments(D, y, w)                  # X'WX, X'Wy, y'Wy and tss in one pass
XtX.quadratic_diagonal(D, V)                 # diag(X V X'), e.g. leverages
XtX.design_finite(D)                         # are all entries finite?
```
]
  ]
]

`design_statistic()` takes one group label per row and gives one row per group, in sorted order, as `rowsum()` does. The weights `w` apply to sums and means alike. The groups can also be a grouping (see #link("#groupings")[Groupings]) or, in R remotely, a column name.

Reference: #link("reference/r/design_statistic.html")[design_statistic], #link("reference/r/design_moments.html")[design_moments], #link("reference/r/design_methods.html")[quadratic_diagonal], #link("reference/r/design_finite.html")[design_finite].

= Threads

The dense matrix, the products and the grouped sums can run on several threads. Results are identical for a given number of threads, whatever the machine.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
options(xtx.threads = 4)     # an integer, 0 for all, or a fraction
                             #   of them; the default is half
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
XtX.threads(4)               # an integer, 0 for all, or a fraction
                             #   of them; the default is half
XtX.threads()                # the number in use
```
]
  ]
]

See #link("performance.html#threads")[Threads].

= Rows and scaling

A design can be subset by rows and scaled by row, without forming the matrix: the variables are subset, and a scale is carried and applied by every product. The results are designs, and the matrix of a subset is identical, bit for bit, to the same rows of the dense matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D[i, ]                             # a design of the selected rows (1-based, negative drops)
c * D; D / k; -D                   # row scaling by a number or one value per row
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
D[i]                               # a design of the selected rows (0-based; slice,
                                   #   integers or booleans; repeats allowed)
c * D; D / k; -D                   # row scaling by a number or one value per row
```
]
  ]
]

Weights are a row scale: `crossprod(D, w * D)` and `D.crossprod(w)` are the same product. A selection keeps the scales of its rows. In Python, `D[i]` always has two dimensions, and columns cannot be selected.

Reference: #link("reference/r/design_methods.html")[Base R methods].

= QR decomposition

`qr()` decomposes a design without forming $X$ or $Q$, from $X'X$, with the pivoting rule of `lm()`. The usual functions take the result in R, and the Python result has the same methods.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
q <- qr(D)                         # QR decomposition, without forming X or Q
qr.coef(q, y)                      # also qr.fitted(), qr.resid(), qr.qty(),
                                   #   qr.qy(), qr.Q(), qr.R(), solve()
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
q = XtX.qr(D)                      # QR decomposition, without forming X or Q
q.coef(y)                          # also q.fitted(), q.resid(), q.qty(), q.qy(),
                                   #   q.Q(), q.R(), q.solve(); q.rank, q.pivot
```
]
  ]
]

Signs of `R` and `Q` can differ from `qr(as.matrix(D))`, and `qr.Q()` and `qr.qty()` return only the first `rank` columns or rows. The Python result differs from R's in three ways: `q.pivot` is 0-based, `q.coef()` gives `nan` where R gives `NA`, and a design whose squares overflow or underflow is rescaled by powers of two, where R falls back to the dense QR. A design made from a numeric matrix is also centered before the factorization in Python, which R does not do. #link("architecture.html#least-squares")[Architecture] explains how the decomposition works.

Reference: #link("reference/r/design_methods.html")[QR decomposition].

= Groupings

A grouping gives each row the number $1..G$ of its group, from one or more key variables, for fixed-effect and cluster computations. It is the $n times G$ indicator matrix of its groups, and the matrix operators work on it without forming that matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
g <- design_groups(D, key)  # key: values in memory, a column name remotely
crossprod(g, x)             # G x k sums of a design or columns, by group
crossprod(w * g, x)         #   weighted
crossprod(g1, g2)           # sparse G1 x G2 row counts
g %*% values                # each row gets the value of its group
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
g = XtX.design_groups(D, key)   # key: an array, a Series, a DataFrame or a list of them
g.T @ D; g.T @ Y                # G x k sums of a design or an array, by group
XtX.design_statistic(D, "sum", by=g)   # the same, as a data frame (also "mean", w=)
g1.T @ g2                       # sparse G1 x G2 row counts
g @ values                      # each row gets the value of its group
```
]
  ]
]

A grouping has `codes`, `G`, `levels` (the key values of each group), `n` and `design` (a list in R, a `Groups` in Python; the codes are `1..G` in both). Results with one row per group are in code order: row `l` is the `l`-th row of `levels`. A missing key (`NA`, `NaN`, SQL `NULL`) is an error, so select the rows with a key first (in R remotely `D[DBI::SQL("cl IS NOT NULL"), ]`, in Python `D[mask]`). The within transformation demeans a column by group: `y - g %*% design_statistic(y, "mean", by = g)` in R (see #link("recipes/demeaning.html#the-within-transformation")[the within transformation]). In Python the key is always given by its values, since a design keeps its terms and not the variables of its formula; `levels=` codes the rows against the levels of an earlier grouping.

Reference: #link("reference/r/design_groups.html")[design_groups].

= R only

The rest of the page is R only.

== Arithmetic and columns of the matrix

A design can be selected by columns, combined with other designs, and given new values of its variables. The dense and sparse matrices and the selected columns are identical, bit for bit, to those of base R on the dense matrix.

#calepin.chunk(eval: false)[
```r
D[, j]                             # columns of the matrix, by number or name
D1 + D2; D1 - D2                   # arithmetic between designs: a design
within(D, x <- 0)                  # new values of variables, same set-up
as(D, "CsparseMatrix")             # the sparse matrix, identical to converting it
```
]

`within()` works in memory. An assignment to an input of a transformation, such as `x` in `ns(x, 3)`, computes the transformation again with the parameters of the training data, so `within(D, x <- 0) %*% beta` gives the predictions at `x = 0`. The difference of two such designs is the Jacobian of a comparison (see #link("recipes/prediction.html#counterfactual-predictions")[Counterfactual predictions]). In Python, `D.to_formulaic("sparse")` gives a SciPy sparse matrix.

Reference: #link("reference/r/design_methods.html")[Base R methods].

== Fitted models

A fitted model gives the design of new data with its own coding: the columns, factor levels and transformations that it uses for prediction.

#calepin.chunk(eval: false)[
```r
design_matrix(fit, newdata = nd)             # the columns of a fitted model
spec <- design_matrix(fit, output = "plan")  # prepare once, reuse per batch
```
]

== Columns

A column holds one value per row: a numeric vector in memory, and remotely a lazy SQL expression that nothing evaluates until a summary, a product or `as.vector()` asks for its values. `D %*% beta`, `rowSums(D)` and `quadratic_diagonal(D, V)` return one, and `with()` makes others from R expressions. An estimator written with columns and products runs unchanged on a data frame and on a database table: see #link("recipes/m_estimation.html")[M-estimation] and #link("recipes/demeaning.html")[Demeaning].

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

Reference: #link("reference/r/design_methods.html")[Base R methods].

== Repeated rows

When a design has far fewer distinct rows than rows, the kernels can compute once per distinct row, with results identical bit for bit. This pays on combinations of designs, such as `D1 - D0`; designs built from a formula cost so little per row that they rarely need it:

#calepin.chunk(eval: false)[
```r
options(xtx.dedup = "auto")  # "auto", TRUE or FALSE
```
]

See #link("recipes/algebra.html#repeated-rows")[Repeated rows]. Python has no such option; `XtX.design_row_groups(D)` returns the groups of identical rows (`codes`, `first` and `counts`, 0-based), found by the same core kernel, to compute once per distinct row and expand with `result[g.codes]`.

== Out of core

Designs can also be built from DuckDB tables or Parquet files, whose rows stay in the database, where products and sums run: see #link("out-of-core.html")[Out-of-core data].

= R and Python

The two packages compute products with the same C kernels, and split the work the same way for a given number of threads (see #link("architecture.html#shared-c-core")[Shared C core]). Their formulas differ, though. The R package's reference is `stats::model.matrix()`, and the Python package's is formulaic's `model_matrix()`. The two formula languages differ in their column names, in the default treatment of a numeric factor, in `C()`, and in the transformations available: formulaic has `bs()` and `cr()` where R has `splines::ns()`. The same formula need not give the same matrix in both languages.
