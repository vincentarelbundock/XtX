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

This page lists what works on a design matrix `D`, in R and in Python code in tabs. The last section compares the two packages in one table: what each has, and what only one of them has.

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
m <- design_matrices(y ~ x * f, d, weights = w)  # aligned design, response and weights
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
from formulaic import model_matrix

m = model_matrix("y ~ x * f", d, materializer=XtX.FormulaicMaterializer)
D, y = m.rhs, m.lhs                          # the design and the response, on the same rows
w = D.column("w")                            # other variables on these rows: weights, offsets
D.model_spec.get_model_matrix(nd)            # new rows, coded as for training
XtX.from_array(X)                            # a dense numeric matrix, as a design
XtX.from_blocks(blocks, n=n)                 # factor codes and numeric columns, without a formula
```
]
  ]
]

The dense matrix, and the sparse one, are identical, bit for bit, to those of `model.matrix()` in R and of formulaic's `model_matrix()` in Python:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
as.matrix(D)                       # the dense matrix, identical to model.matrix()
as(D, "CsparseMatrix")             # the sparse matrix, from the same non-zero values
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
np.asarray(D); D.to_numpy()        # the dense matrix, identical to formulaic's
D.to_sparse(); D.to_sparse("csr")  # the sparse matrix (SciPy, float64), from the same
                                   #   non-zero values, without the dense one
D.to_formulaic()                   # formulaic's ModelMatrix, with its dtypes and
D.to_formulaic("sparse")           #   model spec (pandas, polars, numpy or sparse)
```
]
  ]
]

One difference from formulaic is deliberate. The Python package computes in float64, and converts numeric variables to float64 before it multiplies them in an interaction, where formulaic multiplies in the variables' own dtypes. Interactions of narrow integer (`int8`, `uint8`, `int16`) or `float32` columns can therefore differ: `int8` 100 times 100 is 10000 in `XtX`, and 16 (wrapped around) in formulaic; `float32` 100 times 1.23 is 123.00000190734863, not 123.0. `D.to_formulaic()`, `D.to_sparse()`, the products, subsets and designs of new data all use these float64 values; in `D.to_formulaic()`, a column that is a product involving a numeric variable is always float64, and a column that is one factor's own values keeps formulaic's dtype. Expressions such as `I(a * b)`, and terms scaled by a constant (`a:2`), are evaluated by formulaic in the data's dtypes.

In R, #link("reference/r/design_matrices.html")[`design_matrices()`] returns a list of `x`, `y`, `weights` and `offset` for the same rows after applying `subset` and `na.action`. Use #link("reference/r/design_matrix.html")[`design_matrix()`] when you need only the design.

In Python, formulaic builds the design, and `XtX.FormulaicMaterializer` tells it to make one of `XtX`. A formula with a response gives `m.lhs` and `m.rhs`, both of them designs, on the rows where neither has a missing value. `D.column(expr)` gives other variables on the rows of the design. Select rows of the data frame before you build the design. The options are those of formulaic, such as `na_action` and `context`. See #link("python/formulaic.html")[Formulas with formulaic].

= Products and sums

Products and sums with a design are computed from the factor codes and numeric variables, without the dense matrix. They agree with the dense computation up to floating point rounding.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D %*% B                            # X B
crossprod(D)                       # X'X, an ordinary matrix
crossprod(D, w)                    # X'w
crossprod(D, weights = w)          # the weighted X'WX
crossprod(D[, I], D[, J], weights = w)  # a block of X'WX, without the full product
crossprod(D, Z, weights = w)       # X'WZ of two designs on the same rows
crossprod(D, weights = w, by = g)  # X_g'W_g X_g of each group: a p x p x G array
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
D.T @ Y                            # X'Y (R's crossprod(D, w) is D.T @ w)
D.crossprod(weights=w)             # the weighted X'WX
D[:, I].crossprod(D[:, J], weights=w)  # a block of X'WX, without the full product
D.crossprod(Z, weights=w)          # X'WZ of two designs on the same rows (also D.T @ Z)
D.crossprod(weights=w, by=g)       # X_g'W_g X_g of each group: a (G, p, p) array
D.sum(); D.mean()                  # column sums and means
D.sum(weights=w)                   # weighted column sums
D.sum(axis=1); D.mean(axis=1)      # row sums and means
```
]
  ]
]

A block of the Gram matrix, `crossprod(D[, I], D[, J])`, keeps the requested order and repeats. When the design is wide (the block at most a sixteenth of $X'X$, and $X'X$ with more entries than $4 n a$, $a$ the entries of a row), or when the full product would not take the structured kernels, it is computed from the entries of the selected columns, row by row, without the $p times p$ product: with treatment contrasts on a factor of 20,000 levels, a block of a few columns costs a pass over the rows instead of a $20,000 times 20,000$ matrix. Otherwise it is the full product at the selected columns. Two designs on the same rows in the same order (other formulas on the same data, combinations, columns) give their cross-Gram $X' W Z$ without forming either. Remotely, a block is the Gram matrix of the design at the columns (one scan), and the cross-Gram of two different remote designs is an error.

With `by` (a grouping, or one label per row), `crossprod()` gives the Gram matrix of each group from one pass over the rows (or, for a few large groups of a structured design, averaging 2,000 rows or more, the structured product of each group's rows): `G` blocks of $p times q$, in the order of the groups' levels, each with all the columns (a group without a level of a factor has zeros there). Their sum is $X' W Z$, and $X' W X$ minus the block of a group is the Gram matrix without that group (leave-one-group-out). `groups =` (R: codes `1..G`; Python: 0-based positions) computes a batch of groups, and `max_size` (default $10^8$ values) stops a result of more than `max_size` values with an error that gives its size. In memory only.

Reference: #link("reference/r/design_methods.html")[Base R methods].

= Summaries

These functions compute what estimators need most often: sums and means by group, the moments of a least squares problem, the variance of each prediction (or of the difference between two), the weighted sums of squares of the columns, and a check that every entry is finite.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
design_statistic(D, "sum", by = g)                 # sums or means, by group
design_statistic(D, "sum", by = g, weights = w)    #   weighted sums
design_statistic(D, "mean", by = g, weights = w)   #   weighted means
design_products(D, y = y, w = w, outputs = c("xtwx", "xtwy", "ytwy"))
design_products(D, b, V = V, outputs = c("xb", "diag_xvxt"))
design_products(D, V = V, outputs = "diag_xvxt")   # diag(X V X'), e.g. leverages
design_products(D1 - D0, V = V, outputs = "diag_xvxt")  # variances of differences
design_fuse(a = crossprod(D), b = sum(y^2))        # any operations, in fewer queries
design_products(D, w = w, outputs = "diag_xtwx")   # colSums(w * X^2), without X'WX
design_finite(D)                                   # are all entries finite?
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
XtX.design_statistic(D, "sum", by=g)               # sums or means, by group
XtX.design_statistic(D, "sum", by=g, weights=w)    #   weighted sums
XtX.design_statistic(D, "mean", by=g, weights=w)   #   weighted means
XtX.design_products(D, y=y, w=w, outputs=["xtwx", "xtwy", "ytwy"])
XtX.design_products(D, b, V=V, outputs=["xb", "diag_xvxt"])
XtX.design_products(D, V=V, outputs="diag_xvxt")   # diag(X V X'), e.g. leverages
XtX.design_products(D1 - D0, V=V, outputs="diag_xvxt")  # variances of differences
XtX.design_fuse(a=lambda: D.crossprod(), b=lambda: (y * y).sum())  # any operations, in fewer queries
XtX.design_products(D, w=w, outputs="diag_xtwx")   # (w[:, None] * X**2).sum(0), without X'WX
XtX.design_finite(D)                               # are all entries finite?
```
]
  ]
]

`design_statistic()` takes one group label per row and gives one row per group, in sorted order, as `rowsum()` does. The weights `w` apply to sums and means alike. The groups can also be a grouping (see #link("#groupings")[Groupings]) or, remotely, a column name.

`design_products()` returns the requested outputs by name, a list in R and a dict in Python. `diag_xvxt` does not assume that `V` is symmetric. `diag_xtwx` gives the diagonal of `crossprod(D, weights = w)` from the entries of each row, with memory of order $p$ instead of $p^2$, and the weights can be negative. Both take scaled rows, combinations (`D1 - D0`: the rows are added before the product or the square), column subsets and, remotely, one scan (`diag_xtwx`) or a lazy column (`diag_xvxt`). The variance of a difference or a ratio of two predictions is `diag_xvxt` of `D1 - D0` or `s1 * D1 - s0 * D0`, which includes their covariance.

Reference: #link("reference/r/design_statistic.html")[design_statistic], #link("reference/r/design_products.html")[design_products], #link("reference/r/design_finite.html")[design_finite].

= Fused operations

Use #link("fused-operations.html")[`design_products()`] to request several outputs together. For repeated evaluations in R, #link("reference/r/design_prepare.html")[`design_prepare()`] prepares a plan for the same rows. A Python design keeps what it prepares. Here the response belongs to the loss, so no separate `y` argument is needed.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
m <- design_matrices(y ~ x * f, d)
plan <- design_prepare(m$x)                  # optional: for repeated evaluations
loss <- row_kernel("logit", m$y)             # also "gaussian", "poisson" and "huber"
design_products(plan, b, loss, outputs = c("value", "gradient", "hessian"))
A <- gram_operator(plan, weights = w, ridge = 1)  # X'WX + ridge, never stored in full
A$mult(v)                                    #   its product with v
s <- design_matrix(~ x * f, read, n_chunks = 10, prototype = d)  # rows from read(1), ...
design_reduce(s, function(X, y) crossprod(X, y), "y")  # a sum over the batches
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
m = model_matrix("y ~ x * f", d, materializer=XtX.FormulaicMaterializer)
loss = XtX.row_kernel("logit", m.lhs)        # also "gaussian", "poisson" and "huber"
XtX.design_products(m.rhs, b, loss, outputs=["value", "gradient", "hessian"])
A = XtX.gram_operator(m.rhs, weights=w, ridge=1)  # X'WX + ridge, never stored in full
A.mult(v)                                    #   its product with v
s = XtX.from_batches(m.rhs, read, n_chunks=10)  # rows from read(0), ..., coded as those of m.rhs
XtX.design_reduce(s, lambda X, y: X.T @ y, "y")  # a sum over the batches
```
]
  ]
]

#link("reference/r/gram_operator.html")[`gram_operator()`] multiplies by a weighted Gram without storing the full matrix, for iterative solvers on wide designs. #link("reference/r/design_reduce.html")[`design_reduce()`] adds the results of a function over batches of rows, from a reader, Arrow data or a database.

= Options

The two packages have the same settings, under the same names: the R option `xtx.threads` is `threads` in `XtX.options()`, which returns the previous values of the options it sets, as `options()` does in R.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
options(xtx.threads = 4)     # an integer, 0 for all, or a fraction
                             #   of them; the default is half
old <- options(xtx.remote_compress = FALSE)
options(old)                 # the previous values
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
XtX.options(threads=4)       # an integer, 0 for all, or a fraction
                             #   of them; the default is half
XtX.options()                # every option; "threads" is the number in use
old = XtX.options(remote_compress=False)
XtX.options(**old)           # the previous values
```
]
  ]
]

#table(
  columns: (auto, auto, auto, 1fr),
  align: (left, left, left, left),
  [*R*], [*Python*], [*Default*], [],
  [`xtx.threads`], [`threads`], [half of the available threads], [The threads of the dense matrix, the products and the grouped sums: a count, `0` for all of them, or a fraction of them. Results are identical for a given number of threads, whatever the machine: see #link("performance.html#threads")[Threads].],
  [`xtx.dedup`], [--], [`"auto"`], [Whether the kernels compute once per distinct row: `"auto"`, `TRUE` or `FALSE`. See #link("recipes/algebra.html#repeated-rows")[Repeated rows].],
  [`xtx.structured`], [--], [`TRUE`], [`FALSE` turns off the kernels that use the structure of the columns: the products are then computed row by row.],
  [`xtx.chunk_size`], [--], [`250000`], [Out of core: the rows per batch when a variable is evaluated in R.],
  [`xtx.remote_max_rows`], [--], [`1e5`], [Out of core: the most rows that `as.matrix()` collects without `force = TRUE`.],
  [`xtx.remote_compress`], [`remote_compress`], [`"auto"`], [Out of core: whether products are computed from the distinct rows of the design: `"auto"`, `TRUE` or `FALSE`. See #link("architecture.html#compression")[Compression]. In Python, `materializer_params={"compress": ...}` sets it for one design.],
  [`xtx.remote_compress_ratio`], [`remote_compress_ratio`], [unset], [With `"auto"`, compress only when the distinct rows are also at most that fraction of the rows.],
  [`xtx.remote_compress_max`], [`remote_compress_max`], [`1e6`], [The most distinct rows that a compressed product may have.],
)

A dash means that the Python package has no such setting: its kernels do not group repeated rows, it has no switch for the structured kernels, and its remote designs neither evaluate variables in Python nor collect their rows.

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
D[:, j]; D[i, j]                   # columns, by position, name, slice or mask
D1 - D0; s1 * D1 - s0 * D0         # arithmetic between two designs
```
]
  ]
]

Weights are a row scale: `crossprod(D, weights = w)`, `crossprod(D, w * D)` and `D.crossprod(weights=w)` are the same product. In both languages `weights` goes by name, with designs on both sides: the weighted `X'Wy` of a vector is `crossprod(D, w * y)` in R and `D.T @ (w * y)` in Python. A selection keeps the scales of its rows. In Python, `D[i]` and `D[:, j]` always have two dimensions; `D[i, j]` selects rows then columns, and two arrays at once are an error (write `D[i][:, j]`).

In Python, `D1 - D0` (a `DesignCombination`) and `D[:, j]` (a `DesignColumns`) have the products of designs: `@`, `.T @`, `crossprod(weights=)`, `sum()`, `mean()`, rows, columns, scaling, `design_products()`, `design_statistic()` and `design_finite()`. The rows of the two designs are added before any product, so that `diag_xvxt` of `D1 - D0` has its cross terms. The two designs must have the same columns, the same model spec (one design and `design_matrix(D, data)` of it) and the same rows of their data: data sets of the same length whose missing values drop different rows are an error. A combination has at most two designs, in both languages.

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
                                #   remotely, the name of a column: a RemoteGroups
g.T @ D; g.T @ Y                # G x k sums of a design or an array, by group
XtX.design_statistic(D, "sum", by=g)   # the same, with the names of the groups (also "mean", weights=)
g1.T @ g2                       # sparse G1 x G2 row counts
g @ values                      # each row gets the value of its group
```
]
  ]
]

A grouping in memory has `codes`, `G`, `levels` (the key values of each group), `n` and `design` (a list in R, a `Groups` in Python, which also has `counts`; the codes are `1..G` in both); Python's remote `RemoteGroups` has `G`, `levels`, `counts`, `n` and `design`, and no codes. Results with one row per group are in code order: row `l` is the `l`-th row of `levels`. A missing key (`NA`, `NaN`, SQL `NULL`) is an error, so select the rows with a key first (in R remotely `D[DBI::SQL("cl IS NOT NULL"), ]`, in Python `D[mask]` in memory and `D.filter(~np.isnan(D.column("cl")))` remotely). The within transformation demeans a column by group: `y - g %*% design_statistic(y, "mean", by = g)` in R (see #link("recipes/demeaning.html#the-within-transformation")[the within transformation]). In Python, in memory, the key is given by its values, since a design keeps its terms and not the variables of its formula; `levels=` codes the rows against the levels of an earlier grouping. On a remote design, Python's key is the name of one column of the table and the grouping a `RemoteGroups`: its levels (and `counts`) are read once, in the sorted order of `design_statistic(D, by="g")`, and the operations then group in the database, without fetching the rows' keys. It supports `g.T @ D`, `g.T @ y` (a column, a SQL expression or a column of the design), `g1.T @ g2`, `g @ values` (a lazy column) and `design_statistic(D, by=g)`, not `levels=` or several key variables, and it works only with the design it was made on.

Reference: #link("reference/r/design_groups.html")[design_groups].

= Columns

A column holds one value per row: a numeric vector in memory, and remotely a lazy SQL expression that nothing evaluates until a summary, a product or the values are asked for. A product with coefficients or a row sum returns one, and `with()` in R and `D.column()` in Python make others from expressions of the variables. An estimator written with columns and products runs unchanged on a data frame and on a database table: see #link("recipes/m_estimation.html")[M-estimation] and #link("recipes/demeaning.html")[Demeaning].

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D %*% beta; rowSums(D)              # columns of predictions and row sums
design_products(D, V = V, outputs = "diag_xvxt")$diag_xvxt  # diag(X V X'), a column
with(D, y)                          # a variable of the data, as a column
with(D, ifelse(y > 0, log(y), NA))  # any R expression, SQL remotely,
with(D, pmin(r, 0) + pnorm(eta))    #   ifelse(), pmin(), pnorm() included
x + y; x * 2; x > 0                 # arithmetic and comparisons: a column
exp(x); log(x); round(x)            # math functions, also lgamma() and others
is.na(x)                            # NA and NaN, as in R
sum(x); mean(x); range(x)           # summaries, also min(), max(), any(), all()
as.vector(x); as.data.frame(x)      # read the values into R
Z <- cbind(D, y, x)                 # designs and columns side by side
crossprod(Z); crossprod(Z, w * Z)   # matrix algebra, also crossprod(Z, D),
Z %*% b; colSums(Z); Z[, "y"]       #   t(Z) %*% x, colMeans(), rowSums()
D - Z                               # the columns of a design minus Z
with(D, x, compute = TRUE)          # store a remote column in a temp table
with(D, x, compute = "t")           #   or in a permanent one
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
D @ b; D.sum(axis=1)                # columns of predictions and row sums
XtX.design_products(D, V=V, outputs="diag_xvxt")["diag_xvxt"]  # diag(X V X'), a column
D.column("y")                       # a variable of the data, as a column
D.column("y - 2 * x")               # an expression of the variables (numpy
                                    #   functions, I(), the design's context)
x + y; x * 2                        # arithmetic of columns of one design
(x > 0) & ~np.isnan(y)              # comparisons: Boolean columns
np.maximum(x, 0); XtX.where(x > 0, x, y)  # selection (np.minimum too)
x.sum(); np.mean(x); x.min()        # summaries, also max(); remotely one query
np.exp(x); np.log(x); np.sqrt(x)    # also abs(); log(0) is -Inf, as in R
Z = XtX.column_stack([D, y, x])     # designs and columns side by side
Z.T @ Z; Z.T @ (w[:, None] * Z)     # matrix algebra, also Z.T @ D, y @ x
Z @ b; Z.sum(axis=0); Z[:, 0]
D - Z                               # the columns of a design minus Z
np.asarray(x); x.to_numpy()         # read the values (remotely, one query)
x.to_frame(keep="id")               #   with columns of the data, to match them
```
]
  ]
]

In memory a Python column is a numpy vector, in the order of `np.asarray(D)`. Remotely it is a `RemoteColumn`, and `D.column(expr)` translates the expression to SQL; a string that is not a formula term is used as SQL text, where `log()` is DuckDB's base-10 logarithm. A numpy array does not combine with a remote column, which has no order. A remote column gives what numpy gives on the values that `to_numpy()` reads, where SQL `NULL` is read as `nan`: a comparison with `nan` or `NULL` is `False` (`!=`: `True`), so a Boolean column is never missing, enters arithmetic as 0 and 1, and combines with `&`, `|` and `~`; a missing value makes `sum()`, `mean()`, `min()` and `max()` `nan`, as `np.sum()` (replace it first: `XtX.where(np.isnan(x), 0, x).sum()`).

`cbind()` and `XtX.column_stack()` make a matrix of columns: a dense matrix in memory, and remotely a lazy column with several columns, whose products are one query each. A design enters by its columns, one per factor level, so the products of the design itself (`crossprod(D)`, `crossprod(D, y)`) stay the faster ones for a factor with many levels.

In R, missing values follow R, also in a database: SQL `NULL` is `NA`, `NaN` stays `NaN`, and the summaries give `NA` where base R does. Remotely, an R expression without a SQL translation (a function of yours) is evaluated in R, batch by batch, with a message. Columns of one design combine into one statement, also when they come from separate products; columns of two designs, or stored separately with `compute`, do not. A column is valid while its connection is open, and printing it shows its dimensions and SQL without reading a row (see #link("out-of-core.html#columns")[Columns]).

Reference: #link("reference/r/design_methods.html")[Base R methods].

= New values of variables

A design can be given new values of its variables, with the coding of the training data. An assignment to an input of a transformation, such as `x` in `ns(x, 3)`, computes the transformation again with the parameters of the training data, so the product of the new design with the coefficients gives the predictions at `x = 0`. The difference of two such designs is the Jacobian of a comparison (see #link("recipes/prediction.html#counterfactual-predictions")[Counterfactual predictions]).

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D0 <- within(D, x <- 0)            # new values of variables, same set-up
D0 %*% beta                        # the predictions at x = 0
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
D0 = D.model_spec.get_model_matrix(d.assign(x=0))  # new values of variables, same set-up
D0 @ beta                          # the predictions at x = 0
```
]
  ]
]

Both work in memory only. In Python, the new data are a data frame, also for a design built from a database.

= Out of core

Designs can also be built from DuckDB tables or Parquet files. The rows stay in the database, where products and sums run, and only small tables come back.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
#calepin.chunk(eval: false)[
```r
D <- design_matrix(y ~ x + g, con, table = "d")   # a DuckDB connection
D <- design_matrix(y ~ x + g, "path/*.parquet")   # or Parquet files
crossprod(D); colSums(D)                          # computed in the database
```
]
  ]

  #calepin.elements.tab("Python")[
#calepin.chunk(eval: false)[
```python
M = XtX.FormulaicMaterializer
D = model_matrix("~ x + g", con.table("d"), materializer=M)      # a DuckDB table or query
D = model_matrix("~ x + g", "path/*.parquet", materializer=M)    # or Parquet files
D.crossprod(); D.sum()                               # computed in the database
```
]
  ]
]

See #link("out-of-core.html")[Out-of-core data], and the table below for what works remotely in each language.

= R only

These have no Python equivalent (see the table below).

#calepin.chunk(eval: false)[
```r
design_matrix(fit, newdata = nd)             # the design of a fitted model
spec <- design_matrix(fit, output = "plan")  # prepare once, reuse per batch
options(xtx.dedup = "auto")                  # repeated rows: "auto", TRUE or FALSE
```
]

A fitted model gives the design of new data with its own coding: the columns, factor levels and transformations that it uses for prediction. When a design has far fewer distinct rows than rows, as combinations of designs such as `D1 - D0` often do, `xtx.dedup` lets the kernels compute once per distinct row, with results identical bit for bit (see #link("recipes/algebra.html#repeated-rows")[Repeated rows]); designs built from a formula rarely need it.

Reference: #link("reference/r/design_methods.html")[Base R methods].

= R and Python

The two packages compute products with the same C kernels, and split the work the same way for a given number of threads (see #link("architecture.html#shared-c-core")[Shared C core]). A dash means that the package has no equivalent.

#table(
  columns: (auto, 1fr, 1fr),
  align: (left, left, left),
  [], [*R*], [*Python*],
  [Building designs], [`design_matrix(formula, data)`, `design_matrix(D, nd)`, `design_matrix(X)`, `design_matrices()`], [`model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)` (data frames that Narwhals knows), `XtX.from_array(X)`, `XtX.from_blocks()`],
  [Formulas], [`stats::model.matrix()`: `splines::ns()`], [formulaic's `model_matrix()`: `bs()`, `cr()`, `C()`],
  [Products and sums], [`%*%`, `crossprod()`, `colSums()`, `rowSums()`, `design_statistic()`, `design_products()`, `design_finite()`], [`@`, `D.crossprod()`, `D.T @ y`, `D.sum()`, `D.mean()`, `design_statistic()`, `design_products()`, `design_finite()`],
  [Losses and repeated products], [`row_kernel()`, `design_products()`, `design_prepare()`, `gram_operator()`], [`row_kernel()`, `design_products()`, `gram_operator()`; a design keeps what it prepares],
  [Batches], [`design_reduce()` on local, remote, reader and Arrow data], [`design_reduce()`; `XtX.from_batches(D, read, n_chunks=)`: a reader receives a 0-based batch number],
  [Rows and scaling], [`D[i, ]`, `c * D`, `D / k`], [`D[i]` (0-based), `c * D`, `D / k`],
  [Column selection], [`D[, j]`: numbers, names, logicals; `D[i, j]`], [`D[:, j]`: positions, names, slices, masks; `D[i, j]` with at most one array],
  [QR], [`qr(D)`], [`XtX.qr(D)`; `q.pivot` is 0-based, `nan` for `NA`],
  [Groupings], [`design_groups(D, key)`; the key is values or, remotely, a column name], [`XtX.design_groups(D, key)`; the key is values or, remotely, one column name],
  [Columns], [`with(D, expr)`: R expressions, comparisons, `ifelse()`, `pmin()`, summaries, `cbind()`, `crossprod()`, `%*%`], [`D.column(expr)`: `XtX.column_stack()`, `@`, arithmetic, comparisons, `np.maximum()`, `np.minimum()`, `XtX.where()`, `sum()`, `mean()`, `min()`, `max()` and `exp`, `log`, `sqrt`, `abs`],
  [New values, new data], [`within(D, x <- 0)`, `design_matrix(D, nd)`], [`D.model_spec.get_model_matrix(d.assign(x=0))`, `D.model_spec.get_model_matrix(nd)`],
  [Sparse matrix], [`as(D, "CsparseMatrix")`], [`D.to_sparse()` (CSC or CSR), `D.to_formulaic("sparse")`],
  [Fitted models], [`design_matrix(fit, newdata = nd)`], [--],
  [Design arithmetic], [`D1 + D0`, `D1 - D0`, `s1 * D1 - s0 * D0`; `design_products(D1 - D0, V = V, outputs = "diag_xvxt")`], [`D1 + D0`, `D1 - D0`, `s1 * D1 - s0 * D0`; `XtX.design_products(D1 - D0, V=V, outputs="diag_xvxt")`; rows checked to correspond],
  [Repeated rows], [`options(xtx.dedup)`], [--],
  [Options], [`options(xtx.threads = )` and seven others], [`XtX.options(threads=)` and three others, with the names of R's; see #link("#options")[Options]],
  [Out of core: tables, Parquet], [DuckDB tables and views (`table =`) and Parquet paths], [DuckDB tables, views and queries (`con.table(name)`, `con.sql(query)`) and Parquet paths],
  [Out of core: products], [`crossprod()`, `colSums()`, `design_statistic()`, `design_products()` for direct products], [`crossprod()`, `D.T @ y`, `sum()`, `mean()`, `design_statistic()`, `design_products()` for direct products; weights and responses may be columns],
  [Out of core: columns], [`with(D, expr)`, `D %*% b`, `cbind()`, `crossprod()`, arithmetic, comparisons, `ifelse()`, summaries], [`D.column(expr)`, `D @ b`, `D.sum(axis=1)`, `XtX.column_stack()`, `@`, arithmetic, comparisons, `np.maximum()`, `np.minimum()`, `XtX.where()`, summaries, `exp`, `log`, `sqrt`, `abs`],
  [Out of core: compression], [`options(xtx.remote_compress = )`: `"auto"`, `TRUE`, `FALSE`], [`XtX.options(remote_compress=)`, or `materializer_params={"compress": ...}` for one design: `"auto"`, `True`, `False`],
  [Out of core: row selection], [`D[i, ]`, scaling], [`D.filter(predicate)`, `s * D` (a number or a column of `D`)],
  [Out of core: stored columns], [`with(D, x, compute = TRUE)`], [--],
  [Out of core: transformations], [`poly()`, splines evaluated by R], [--],
)

The formula languages differ. The R package's reference is `stats::model.matrix()`, and the Python package's is formulaic's `model_matrix()`. They differ in their column names, in the default treatment of a numeric factor, in `C()`, and in the transformations available: formulaic has `bs()` and `cr()` where R has `splines::ns()`. The same formula need not give the same matrix in both languages.
