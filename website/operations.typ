#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [R vs. Python])
#metadata((title: "R vs. Python")) <website-metadata>

#title()

This page gives the call for each operation in both languages. The guides for #link("r.html")[R] and #link("python.html")[Python] explain them, with examples.

In the tables, `D` is the design of `~ x * f` for a data frame `d`, `X` its matrix, `y` and `w` hold one number per row, `b` one number per column, and `V` is a covariance matrix. `g` and `h` are groupings. In Python, `M` is `XtX.FormulaicMaterializer`.

#let equivalents(..cells) = table(
  columns: (1fr, 1.6fr, 1.6fr),
  align: (left, left, left),
  table.header([], [*R*], [*Python*]),
  ..cells.pos(),
)

= Making a design

#equivalents(
  [Formula and data frame], [`design_matrix(~ x * f, d)`], [`model_matrix("~ x * f", d, materializer=M)`],
  [With the response], [`m <- design_matrices(y ~ x * f, d)` \ `m$x`, `m$y`], [`m = model_matrix("y ~ x * f", d, materializer=M)` \ `m.rhs`, `m.lhs`],
  [Weights on the same rows], [`design_matrices(y ~ x * f, d, weights = w)$weights`], [`D.column("w")`],
  [Some rows of the data], [`design_matrices(y ~ x * f, d, subset = x > 0)$x`], [`model_matrix("~ x * f", d[d.x > 0], materializer=M)`],
  [Numeric matrix], [`design_matrix(X)`], [`XtX.from_array(X)`],
  [Factor codes, no formula], [`design_blocks(blocks, n = n)`], [`XtX.from_blocks(blocks, n=n)`],
  [New data], [`design_matrix(D, new)`], [`D.model_spec.get_model_matrix(new)`],
  [New data, fitted model], [`design_matrix(fit, newdata = new)`], [none],
  [Coding, kept for later], [`design_matrix(D, output = "plan")`], [`D.model_spec`],
  [New values of a variable], [`within(D, x <- 0)`], [`D.model_spec.get_model_matrix(d.assign(x=0))`],
  [Data in pieces], [`design_matrix(~ x * f, read, n_chunks = 4, prototype = d)`], [`XtX.from_batches(D, read, n_chunks=4)`],
  [Size], [`dim(D)`], [`D.shape`],
  [Column names], [`colnames(D)`], [`D.columns`],
  [Variable of the formula], [`with(D, x)`], [`D.column("x")`],
  [Dense matrix], [`as.matrix(D)`], [`np.asarray(D)`],
  [Sparse matrix], [`as(D, "CsparseMatrix")`], [`D.to_sparse()`],
)

= Products and sums

#equivalents(
  [$X b$], [`D %*% b`], [`D @ b`],
  [$A X$], [`A %*% D`], [`A @ D`],
  [$X^top X$], [`crossprod(D)`], [`D.crossprod()`],
  [$X^top y$], [`crossprod(D, y)`], [`D.T @ y`],
  [$X^top W X$], [`crossprod(D, weights = w)`], [`D.crossprod(weights=w)`],
  [$X^top W y$], [`crossprod(w * D, y)`], [`D.T @ (w * y)`],
  [$X^top Z$, two designs], [`crossprod(D, Z)`], [`D.T @ Z`],
  [$X^top W Z$, two designs], [`crossprod(D, Z, weights = w)`], [`D.crossprod(Z, weights=w)`],
  [Block of $X^top X$], [`crossprod(D[, 1:2], D[, 3:4])`], [`D[:, 0:2].crossprod(D[:, 2:4])`],
  [$X^top X$ of each group], [`crossprod(D, by = d$firm)`], [`D.crossprod(by="firm")`],
  [Column sums], [`colSums(D)`], [`D.sum()`],
  [Column means], [`colMeans(D)`], [`D.mean()`],
  [Weighted column sums], [`colSums(w * D)`], [`D.sum(weights=w)`],
  [Weighted column means], [`design_statistic(D, "mean", weights = w)`], [`D.mean(weights=w)`],
  [Row sums], [`rowSums(D)`], [`D.sum(axis=1)`],
  [Diagonal of $X^top W X$], [`gram_diagonal(D, weights = w)`], [`XtX.gram_diagonal(D, weights=w)`],
  [Diagonal of $X V X^top$], [`quadratic_diagonal(D, V)`], [`XtX.quadratic_diagonal(D, V)`],
  [$X^top W X b$, without $X^top W X$], [`gram_operator(D, weights = w)$mult(b)`], [`XtX.gram_operator(D, weights=w).mult(b)`],
  [Whether all entries are finite], [`design_finite(D)`], [`XtX.design_finite(D)`],
)

= Rows, columns and scales

#equivalents(
  [Some rows], [`D[c(1, 3), ]`], [`D[[0, 2]]`],
  [Some columns], [`D[, c("x", "fb")]`], [`D[:, ["x", "f[T.b]"]]`],
  [Scaled rows], [`w * D`], [`w * D`],
  [Combination of two designs], [`D - 2 * Z`], [`D - 2 * Z`],
  [Columns side by side], [`cbind(D, y)`], [`XtX.column_stack([D, y])`],
  [Columns minus numbers], [`design_sweep(D, colMeans(D))`], [`XtX.design_sweep(D, D.mean())`],
)

= Groups

#equivalents(
  [Sums by group], [`design_statistic(D, "sum", by = d$firm)`], [`XtX.design_statistic(D, "sum", by="firm")`],
  [Weighted means by group], [`design_statistic(D, "mean", by = d$firm, weights = w)`], [`XtX.design_statistic(D, "mean", by="firm", weights=w)`],
  [Grouping], [`design_groups(D, d["firm"])`], [`XtX.design_groups(D, "firm")`],
  [Grouping by two variables], [`design_groups(D, d[c("firm", "year")])`], [`XtX.design_groups(D, ["firm", "year"])`],
  [Sums from a grouping], [`crossprod(g, D)`], [`g.T @ D`],
  [Weighted sums], [`crossprod(w * g, D)`], [`g.T @ (w * D)`],
  [Rows per group], [`design_statistic(g, "counts")`], [`g.counts`],
  [Rows per pair of groups], [`crossprod(g, h)`], [`g.T @ h`],
  [Value of its group, for each row], [`g %*% seq_len(g$G)`], [`g @ np.arange(1, g.G + 1)`],
  [Column minus its group means], [`y - g %*% design_statistic(y, "mean", by = g)`], [`y - g @ (g.T @ y / g.counts)`],
  [Whether one grouping is nested in another], [`design_statistic(g, "nested", by = h)`], [`XtX.design_statistic(g, "nested", by=h)`],
)

= Least squares

#equivalents(
  [Decomposition], [`q <- qr(D)`], [`q = XtX.qr(D)`],
  [Coefficients], [`qr.coef(q, y)`], [`q.coef(y)`],
  [Fitted values], [`qr.fitted(q, y)`], [`q.fitted(y)`],
  [Residuals], [`qr.resid(q, y)`], [`q.resid(y)`],
  [$Q^top y$], [`qr.qty(q, y)`], [`q.qty(y)`],
  [$Q$], [`qr.Q(q)`], [`q.Q()`],
  [$R$], [`qr.R(q)`], [`q.R()`],
  [Rank], [`q$rank`], [`q.rank`],
  [Order of the columns], [`q$pivot`, from 1], [`q.pivot`, from 0],
  [Weighted coefficients], [`qr.coef(qr(sqrt(w) * D), sqrt(w) * y)`], [`XtX.qr(np.sqrt(w) * D).coef(np.sqrt(w) * y)`],
)

= Several results at once

Here `fun(X, b, y)` returns a named loss and score as in #link("fused-operations.html")[Fused operations].

#equivalents(
  [Prepare a function], [`step <- design_prepare(fun, D, fixed = list(y = y))`], [`step = XtX.design_prepare(fun, D, fixed={"y": y})`],
  [Reuse local data], [`owned <- design_own(D, fixed = list(y = y))`], [`owned = XtX.design_own(D, fixed={"y": y})`],
  [Compile before binding], [`bind <- design_compile(fun, fixed = "y")` \ `step <- bind(D, fixed = list(y = y))`], [`plan = XtX.design_compile(fun, fixed="y")` \ `step = plan.bind(D, fixed={"y": y})`],
  [Select an output], [`step(b = b, outputs = "loss")$loss`], [`step(b=b, outputs="loss")["loss"]`],
  [Inspect without execution], [`design_explain(step, outputs = "loss")`], [`XtX.design_explain(step, outputs="loss")`],
  [Group by firm], [`bind(D, fixed = list(y = y), by = d$firm)`], [`plan.bind(D, fixed={"y": y}, by=d["firm"])`],
  [Sum over batches], [`design_reduce(s, function(X, y) crossprod(X, y), "y")`], [`XtX.design_reduce(s, lambda X, y: X.T @ y, "y")`],
)

Here `s` is the design of data in pieces.

= Databases and Parquet files

`con` is a connection to DuckDB with the table `t`, and `R` the design of `y ~ x * f` for this table. A vector cannot be matched with the rows of a database. In R, a string is the name of a column, and SQL is marked with `DBI::SQL()`. In Python, a string that is a single name is a column, and another string is SQL.

#equivalents(
  [Table], [`design_matrix(y ~ x * f, con, table = "t")`], [`model_matrix("~ x * f", con.table("t"), materializer=M)`],
  [Table of another database], [`design_matrix(y ~ x * f, con, table = "t")`], [`model_matrix("~ x * f", con, materializer=M, materializer_params={"table": "t"})`],
  [Parquet files], [`design_matrix(y ~ x * f, "data/*.parquet")`], [`model_matrix("~ x * f", "data/*.parquet", materializer=M)`],
  [Rows of a query], [none: make a view], [`model_matrix("~ x * f", con.sql("SELECT * FROM t WHERE x > 0"), materializer=M)`],
  [$X^top X$], [`crossprod(R)`], [`R.crossprod()`],
  [$X^top y$], [`crossprod(R, "y")`], [`R.T @ "y"`],
  [$X^top W X$], [`crossprod(R, weights = "w")`], [`R.crossprod(weights="w")`],
  [With an expression], [`crossprod(R, DBI::SQL("y * w"))`], [`R.T @ "y * w"`],
  [Column means], [`colMeans(R)`], [`R.mean()`],
  [Sums by group], [`design_statistic(R, "sum", by = "firm")`], [`XtX.design_statistic(R, "sum", by="firm")`],
  [Grouping], [`design_groups(R, "firm")`], [`XtX.design_groups(R, "firm")`],
  [Keep group results in SQL], [`design_groups(R, "firm", lazy = TRUE)`], [`XtX.design_groups(R, "firm", lazy=True)`],
  [Grouping by two variables], [`design_groups(R, c("firm", "year"))`], [none],
  [Column of the table], [`with(R, y)`], [`R.column("y")`],
  [Residuals, as a column], [`with(R, y) - R %*% b`], [`R.column("y") - R @ b`],
  [Conditional column], [`with(R, ifelse(x > 0, y, 0))`], [`XtX.where(R.column("x") > 0, R.column("y"), 0)`],
  [Larger of two values], [`with(R, pmax(y, 0))`], [`np.maximum(R.column("y"), 0)`],
  [Sum of a column], [`sum(with(R, y))`], [`R.column("y").sum()`],
  [Some rows], [`R[with(R, x > 0), ]`], [`R.filter(R.column("x") > 0)`],
  [Some columns], [`R[, c("x", "fb")]`], [none],
  [Scaled rows], [`with(R, w) * R`], [`R.column("w") * R`],
  [Columns side by side], [`cbind(R, with(R, y))`], [`XtX.column_stack([R, R.column("y")])`],
  [Diagonal of $X V X^top$, as a column], [`quadratic_diagonal(R, V)`], [`XtX.quadratic_diagonal(R, V)`],
  [Values of a column], [`as.data.frame(with(R, y), keep = "id")`], [`R.column("y").to_frame(keep="id")`],
  [Column stored in a temporary table], [`with(R, y^2, compute = TRUE)`], [none],
  [Column stored in a permanent table], [`with(R, y^2, compute = "name", overwrite = TRUE)`], [none],
  [Rows of the matrix], [`as.matrix(R)`], [none],
  [Coefficients], [`qr.coef(qr(R), "y")`], [`XtX.qr(R).coef("y")`],
  [Coefficients, with one query less], [`qr.coef(qr(R, y = "y"), "y")`], [`XtX.qr(R, y="y").coef("y")`],
  [Sum over batches], [`design_reduce(R, function(X, y) crossprod(X, y), "y")`], [`XtX.design_reduce(R, lambda X, y: X.T @ y, "y")`],
  [Design of a fitted model], [`design_matrix(fit, con, table = "t")`], [none],
  [Terms that SQL cannot compute, such as `poly()`], [evaluated in R (DuckDB only)], [none],
)

Neither language has these for a remote design: rows by number, new values of variables, combinations of two designs, products of two designs, `crossprod()` by group, `gram_operator()` and `design_finite()`.

= Options

#equivalents(
  [Threads], [`options(xtx.threads = 4)`], [`XtX.options(threads=4)`],
  [Most distinct rows for compressed batches], [`options(xtx.remote_compress_max = 1e6)`], [`XtX.options(remote_compress_max=1e6)`],
  [Compute once for equal rows], [`options(xtx.dedup = "auto")`], [none],
  [Use the structure of the columns], [`options(xtx.structured = TRUE)`], [none],
  [Rows per batch, for variables evaluated in R in batches], [`options(xtx.chunk_size = 250000)`], [none],
  [Most rows that `as.matrix()` reads from a database], [`options(xtx.remote_max_rows = 1e5)`], [none],
)

= What differs behind the same call

- *Formulas.* R follows `model.matrix()`, and Python formulaic's `model_matrix()`. The names of the columns differ (`fb` and `f[T.b]`), and so do the transformations: `splines::ns()` in R, `bs()` and `cr()` in Python.
- *Counting.* Batches, columns, the argument `groups` and raw block codes count from 1 in R and from 0 in Python. Grouping objects use one-based codes in both languages. Pass the grouping itself to `codes` as in the #link("r.html#columns-from-groups")[R] and #link("python.html#columns-from-groups")[Python] examples.
- *Missing results.* `NA` in R is `nan` in Python.
- *Arrays by group.* `crossprod()` with `by` gives a $p times p times G$ array in R and a $(G, p, p)$ array in Python.
- *Names of groups.* For a local formula design, `design_groups()` finds names in the model frame in R and in the source data in Python. Python also accepts a name in `by` for ordinary statistics and cross-products. When binding a prepared function in either language, pass key values or a grouping for local data and a column name for DuckDB.
- *Results by group.* `design_statistic()` gives a matrix with named rows in R. In Python it gives an object with `values`, `index` and `columns`.

The products use the same C code in both languages: see #link("architecture.html#shared-c-core")[Architecture].
