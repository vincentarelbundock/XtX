# XtX 0.0.1.9

## Breaking changes

* Removed `gram_diagonal()` and `quadratic_diagonal()`. In memory, use
  `diag(crossprod(D))` and `diag(D %*% V %*% t(D))` inside `design_fuse()`.
  The latter respects the written product order, which can change rounding.
  There is no equivalent remote prediction variance operation in this release.
* Blocks now defer supported ordinary double matrix products. Unused
  operations can be skipped along with their errors and warnings. Use
  `design_compute()` to force a result. Ordinary products in loops run
  eagerly. Put a block inside each iteration to optimize its products.

## In-memory execution

* For factor designs with index maps, prediction and variance can use
  ordered per-level tables while preserving the two products in
  `diag(X %*% V %*% t(X))`. Large tables fall back to row evaluation.

* `design_fuse()` can stream `diag(X %*% V %*% t(X))` for ordinary double
  matrices when the block computes `V`, including `solve(crossprod(X))`.
  Ineligible operands can still require the full product.

* Compiled row expressions validate dense Hessian panels as they are
  packed. An unsafe panel discards all partial results before replay.

## Numerical changes

* Remote and in-memory `qr()` now derive centering from the terms of the
  design. Remote interactions such as `~ age + age:ts` with timestamps in
  epoch seconds could silently give wrong coefficients and fitted values.
  When the terms cannot establish a valid shift, QR works with the original
  columns and can use extra passes over the rows.

# XtX 0.0.1.8

* **Breaking change**: `design_matrix(fit)` and `design_matrix(fit, newdata = )` accept
  only the classes of models listed in `?design_parts`, each tested against its
  own `model.matrix()` and `predict()`. Any other model is an error, also with
  `fallback = TRUE` and on remote data, even if it inherits from `lm` or `glm`.
  The matrix of new data could be wrong without a warning: `fixest::feols()` and
  `rms::ols()` took the factor levels of the new data, which swaps categories
  when their order differs, and a `gam` lost the columns of its smooth terms.
  Use `design_matrix(design_matrix(formula, train), new)`, or write a method.
* `design_parts()` is exported: a package, or a user, supports a class of models
  with a method. A design whose columns are not the coefficients of the fit is an
  error, and so is a variable whose levels or contrasts the fit does not store,
  such as a character variable with `nlme::gls()`.
* `design_matrix(fit, new)` is `design_matrix(fit, newdata = new)`. It went to
  `model.matrix()`, which needs the response in the new data. `contrasts.arg` and
  `xlev` with a fitted model are errors.
* `design_matrix(plan, data, fallback = TRUE)` is an error when `data` has a new
  factor level, as without `fallback`. It returned a matrix with other columns
  than those of the plan.
* `design_groups(D, key, levels = )` is an error when `levels` has a missing value
  or two equal rows, as in Python. The first of the two was taken in memory, and
  a database repeated the rows of `D`. Groups are now coded and matched by the
  same C code as in Python; matching new rows to levels takes less time.
* Times in `levels`, and in the lookups `g %*% v` of a design on a database, are
  compared to the microsecond, not by their text, which has no fractions of a second:
  the levels of a `TIMESTAMP` column gave an error, or missing values. Times of a
  database that R cannot hold, such as nanoseconds, are an error.
* `as.matrix()` of a design with a large factor or an interaction of factors, and of
  some columns of a design, takes less time.
* `na.action` is honoured with a formula, as in `model.frame()`, in memory and on
  a database. It was ignored: with `na.fail`, rows with missing values were
  dropped. Without it, `getOption("na.action")` applies, as in `model.matrix()`.
* `rbind()` of designs gives the matrix of their rows, as `cbind()` does of their
  columns; it gave a matrix of internal pieces. `anyNA()` and `is.na()` see the
  missing values of a design, and `cbind()`, `rbind()` and `mean()` read the values of
  a grouped statistic that `design_fuse()` or `lazy = TRUE` has deferred.
* A factor made by hand with codes outside its levels gives missing values in
  `as.matrix()` of a design, as in its products; memory beside the contrasts was read.
* A rewording of `model.matrix.default()` in a new version of R no longer turns
  designs into dense matrices without a word: XtX runs the function of R whatever
  its text, and warns if it cannot.
* Loading the package takes a third of the time; the first design does that work.
* Products of a design made from a matrix no longer copy it: `D %*% b` is several times
  faster, and `quadratic_diagonal()` up to twice as fast.
* A `design_fuse()` block takes less time in memory: the gradient of a loss alone, as
  `crossprod(D, plogis(D %*% b) - y)`, half as much on 100,000 rows, and a block of
  1,000 rows up to a third less. A repeated expression is computed once.
* Sums of millions of rows lose fewer digits: the error of `X'X`, `X'y` and sums by
  group of 1e7 rows was up to 9e-11, and is now 2e-14.
* Products take a logical vector or matrix as 0 and 1, as in base R:
  `crossprod(D, y > 0)`, `D %*% keep`, `keep * D`. They were errors.
* `D %*% B`, `tcrossprod(D, B)` and `g %*% M` keep the column names of the matrix,
  in memory and on a database.
* `design_statistic(with(R, y), "sum", by = "g")`, on a database, accepts the name of a
  column in `by` for sums and means too.
* On a DuckDB connection with `bigint = "integer64"`, a BIGINT column is a number: it can be
  a weight, a response or a variable of the formula in SQL.
* A design whose connection is closed, or that comes from another session, says so.
* Rows of a design (`D[boot, ]`, 50 times) and products of some of its columns
  (`D[, j] %*% b`, 15 times) are faster on large data.
* A matrix term with attributes (`I(ns(x, 6))`), a labelled variable or a factor with
  contrasts no longer makes the design copy every other variable of the data (#25).
* An expression in a `design_fuse({ })` block has the same value as outside of
  it. `s[["x"]] <- 0` was ignored, `names(s)`, `is.na(s)`, `is.numeric(s)`,
  `isTRUE(sum(z) > 0)`, `identical()` and `c()` answered about an internal
  object, and `if`, `ifelse()`, `order()`, `data.frame()`, `qr()` and many
  others stopped. A function that XtX does not know now gets ordinary values.
  Functions of other packages no longer defer their operations: their results
  are the same, with more queries. A block can contain another block. An argument
  of a function that nothing uses is not evaluated, as elsewhere in R, and a
  function that the block returns finds the values that it needs.
* `crossprod(D, E)`, with `E` a copy of the design `D` whose variables were changed
  (`E$vars$x <- z`), uses the new values. It returned `crossprod(D)`.
* A matrix of one column with a value per row scales a design, `exp(D %*% b) * D`, also
  outside a `design_fuse()` block. It was an error there, and only there.
* In `design_fuse(a = , b = )`, an expression no longer depends on those beside
  it. Two operations on a new design with `poly()`, `scale()`, `ns()` or `bs()`
  on a table of 2,000 rows or more stopped with "promise already under
  evaluation", and a warning, a block or contrasts of one expression could
  reach another.
* When the database stops a query of `design_fuse()` (an interrupt, a timeout, a
  lost connection), the operations that share it are no longer sent again one by
  one.
* `qr()` is as accurate as `lm()` on badly conditioned designs, in memory and in
  a database: nearly collinear columns, powers of a variable, times in seconds
  since 1970. The standard errors from `qr.R()` could be off by 1e-6 to 40%
  without a warning, and for powers up to 9 the coefficients could be useless
  and a dependent column kept. One or two more passes over the rows now correct
  the few columns that `X'X` cannot factor. In a database, each pass is a query.
  Other designs take the time they took.
* `qr()` of a design with many such columns, such as `~ unit * t` with `t` in
  seconds since 1970, no longer factors again for each of them: with 150 units
  of 40 rows it took 5 seconds, and takes 0.1. A remote design whose columns are too nearly
  collinear for `X'X` is no longer an error.
* `D %*% b` of a remote design is an error when the table has a new level of a
  factor since the design was made, as `crossprod(D)` was. The row had a
  missing value, or that of the reference level, without a warning.
* `quadratic_diagonal()` of a remote design is accurate for variables of very
  different sizes, such as a year and its square. Leverages and the variances
  of fitted values could be several times too large, or negative.
  So are its values for a covariance matrix with zeros, for a variable that the
  fit dropped, and for a matrix that is not a covariance matrix.
* Groupings: `design_statistic()` and `rowsum()` use the weights of `w * g`; a
  grouping given twice in a list no longer takes the place of another; the levels
  of a logical key code new rows; a text key has the same order on new data,
  also for a design made in a database; a logical key given by its name has the
  levels 0 and 1, as one given by its values; and dates with a fraction of a day stay apart. A DuckDB table whose groups change
  under a design is an error.
* A design on a DuckDB table keeps that table: a new temporary table of the
  same name, or `USE`, no longer changes the results. A relative Parquet path
  still means the same file after `setwd()`, and a file whose name has `[`,
  `*` or `?` is read as that file.
* A design on a DuckDB view or query stops when a temporary table made later
  hides a table that the view or query reads. It read the temporary table,
  without a warning. Each statement on a view takes about 1 ms more.
* A design on a DuckDB view no longer ends the user's open transaction, and
  `pnorm()`, `expm1()` and `round()` of its columns work after a rollback.
* A term evaluated in R, such as `rank(x)`, works on a remote design with
  selected rows.
* On a database, `design_matrices(subset = x > cut0)`, where `cut0` is a number or
  a string of R, sends its value with the condition, as does `x %in% ids` for up
  to 1000 values. The whole table was read and written back (18 times slower with
  500,000 rows and 35 columns).
* On DuckDB, `design_fuse()` computes `crossprod(N, N / d)`, with `N` the sums
  of weights by pair of groups, in R from `N`, instead of by a join in the
  database: up to 20 times faster with many groups, but 2 times slower with 200
  by 50 groups and 2 million rows.
* In a session whose locale is not UTF-8, such as `LC_ALL=C`, text with accents
  in an expression on a database matches the rows, and a table whose name has
  accents is found. Products were 0, without a warning.
* A formula on remote data without `na.action` follows `getOption("na.action")`,
  as one in memory. It dropped the rows with a missing value even with
  `"na.fail"` or `"na.pass"`.
* `design_matrix(fallback = TRUE)` no longer accepts a call that is an error
  without it: `data` with `newdata`, or `contrasts.arg` or `xlev` with a fitted
  model.
* The table that `with(D, expr, compute = "name")` makes holds only the columns
  of the data and the values. It also had internal columns, `__xtx_...`.
* On databases other than DuckDB, `with(D, expr, compute = "name")` works, also
  with `overwrite = TRUE`, which leaves the old table if it fails (and drops no table that it did not make), and temporary lookup tables are dropped once nothing
  uses them.
* On MySQL, products and sums by several groupings work on a design that reads a
  temporary table of XtX (a lookup, or a stored column): "Can't reopen table". On
  MySQL and MariaDB, `qr.fitted()` and `qr.resid()` work.
* `design_matrix()` and `design_matrices()` stop when the data are a dplyr table
  in a database, and say what to do instead. They used to read all its rows into
  memory without a message.
* `within(D, x <- 0.5)` no longer has a special path for a variable with one
  value for every row. The new design is faster to build, and most products
  take the same time or less. Products with many coefficient vectors at once
  can be slower.
* `qr()` drops a column that is a combination of nearly equal columns, as
  `lm()` does. With `~ price + lagged + change`, where `change` is `price -
  lagged` and small, it could keep the three: standard errors were then
  millions of times too large, without a warning. In memory and in a database.
* In SQLite, text in a numeric column, such as `"NA"` or `""` from a CSV file,
  is an error that names the column. It counted as 0, without a warning. The
  same inside an expression, such as `DBI::SQL("y * 2")`, and in a `subset`.
* `crossprod(D, y)`, `colSums(D)` and `gram_diagonal(D)` stay fast for factors
  with many levels. They were 10 to 100 times slower for one factor of more
  than about 2,900 levels, or for two, such as firms and workers, whose
  numbers of levels multiply to more than about 8 million.
* `design_groups()` reads keys of 64-bit integers (package `bit64`), and text
  with accents as `read.csv()` gives it. It misread the first and refused the
  second.
* An interaction of exactly 32 variables is no longer an error.
* `crossprod()` and `qr()` no longer hang in a forked process, such as a worker
  of `parallel::mclapply()`, when the BLAS of R uses OpenMP threads.
* Remote queries always quote column names, so `y^2` of a column with a name
  such as `year` or `my y` takes the same work as with a plain name.
* `g %*% values` on a remote design no longer leaves a temporary table on the
  connection for each call: the table goes once nothing refers to it.
* `any()` and `all()` of a remote column work on a table without rows: they
  give `FALSE` and `TRUE` as in memory, and used to fail.
  `design_statistic(x, "mean")` of remote columns takes one query, not two.
* The temporary table of `with(D, expr, compute = TRUE)` also goes once
  nothing refers to it.
* A function of yours in `with(D, f(x))` on a remote design gives the result
  that it has in memory when it calls `nchar()`, `unique()`, `is.numeric()`,
  `c()` or a similar function of R: it is then evaluated in R. The result
  could be wrong without a warning, as could `with(D, is.numeric(x))`. The
  functions that have a SQL translation also have it there.
* `factor(x)` and `as.factor(x)` in the formula of a remote design have the levels of
  `model.matrix()` when a value occurs only in rows left out for a missing
  value of another variable.
* Inside a transaction, `design_fuse()` reports the error of the database, and
  not that the transaction is aborted.
* `design_fuse()` computes `e * D[, j]` for a vector `e` made in the block.
* In SQLite, the square root of a negative number drops the row, as in the
  other databases. It was an error with RSQLite.
* The designs of Parquet files share one private DuckDB. Each used to start
  its own, with as many threads as the machine has cores.
* `qr.coef()` on a remote design keeps its accuracy when the design is badly
  conditioned: nearly collinear columns, or variables far from zero that
  cannot be centered, such as `~ z + f:x`. The coefficients could be wrong by
  several percent without a warning. They are now refined from the rows, with
  one to three more queries for such designs only.
* `qr()` of a remote design stops when the squares of a column underflow. It
  used to drop the column. `qr.Q()` of a design of rank 0 has a clear error.
* `qr()` of a remote design without numeric variables no longer reads a sample
  of rows, and `qr.qty(q, y)` after `q <- qr(D, y = y)` sends no query.
* `qr(D, y = "wage")` of a remote design takes the response by name, as
  `qr.coef()` does. It used to need `with(D, wage)`.
* `qr.coef()` on some columns of a remote design (`qr(D[, j])`) usually reads the
  rows once, and returns the attribute `"moments"`, as on the whole design.
* `mean()` of a design is an error that names `colMeans()`; it gave `NA` with a
  warning. `sd()` and `median()` of a remote column say what to write instead.
* `crossprod(D, "y")` of a design in memory says that `y` holds one numeric value
  per row. The error used to name an internal argument, `w`.
* The products of `D1 - D0`, such as `(D1 - D0) %*% b`, `crossprod(D1 - D0)` and
  `quadratic_diagonal(D1 - D0, V)`, leave out the terms that have the same values
  in both designs, and the products of some columns, `D[, j]`, the terms without
  one of them. With 100,000 rows and one variable of `~ x + z + f` changed, they
  take less than half of the time. The results are the same up to rounding.
* The options `xtx.remote_compress` and `xtx.remote_compress_ratio`, off by
  default, are gone. Compress a block explicitly with
  `design_fuse(compress = TRUE)`. `xtx.remote_compress_max` still limits the
  number of distinct rows there and in `design_reduce(compress = TRUE)`.
* A lazy statistic by group that is joined to the rows, such as the means of
  `x - g %*% design_statistic(x, "mean", by = g)`, checks its key once per
  group and no longer once per row. Every statistic now reports a missing key
  by the name of its variable.
* Remote `crossprod(D, Y)` skips the unused response crossproducts. Wide
  queries respect database column limits and `design_fuse()` checks the
  combined group size before merging scans.
* `design_fuse()` no longer slows down products of designs with many factors:
  it sends the statements of the separate calls where merging them would compute
  sums that nobody needs. `design_explain()` shows these statements, also for a
  design whose levels were already read.
* Remote products of designs with several factors group the rows once by all of
  them when they have at most 10,000 cells together, and add up the cells.
  `crossprod()` with five factors of four levels is 1.5 to 5 times as fast on
  DuckDB, 6 times on PostgreSQL, and 7 to 11 times on SQLite and MariaDB, which
  read the table again for each pair of factors.
* DuckDB groups an integer factor of a remote design by its values and not by
  their text. A `factor()` of a `BIGINT`, `DOUBLE` or `DECIMAL` column of whole
  numbers is now computed in the database, and levels above 2^53 stay apart.
  Where R would have to read the rows of such a factor, and round its values,
  there is an error.
* Groups of a remote design follow one rule. Every statistic by a column, by a
  grouping and by a list of groupings has the same groups in the same order:
  numbers by value, text in the C locale, a DuckDB `ENUM` as its type declares
  it. Sums and means by a text column used to follow the locale of the session,
  and the other statistics did not, so `cbind()` of a mean and a standard
  deviation could mix two groups. The rows of a statistic by a logical column
  are named `FALSE` and `TRUE`, and a grouping by it has the levels 0 and 1, as
  in memory.
* Keys that R rounds, such as `BIGINT` values from 2^53, `UBIGINT` or
  `DECIMAL`, no longer merge groups or repeat the rows of
  `x - g %*% design_statistic(x, "mean", by = g)`. The levels of such a key are
  strings with all the digits. A `TIME` column can be a key too.
* A missing group key is an error for every statistic, and for the sparse
  products of `design_fuse()`, which dropped its rows, with one message.
  Remote sums and means used to give it a row named `NA`, with a warning.
* `design_statistic(with(D, y), "sum")` and `"mean"` work on a table without
  rows, and `"nobs"` by group on a connection with `bigint = "integer64"`.
* `"v1" * D` works when a factor of `D` is looked up in a joined table whose
  column has the same name.
* Remote products handle extreme row scales and weights more accurately. The
  scan computes plain products and counts the rows with a value too large or
  too small for them. Only then is it sent again with slower, guarded ones.
  Weighted `crossprod()` of many numeric variables takes less than half the
  time. With `na.pass`, a missing value in one column
  of a matrix transform leaves the other columns usable.
* Expressions evaluated in R over a table attached to DuckDB, such as one of
  SQLite, no longer run a query for each gap in its row numbers.
* Several values in R are never paired with the rows of a remote table, which
  have no order. `with(D, y * w)`, `with(D, ifelse(w > 3, y, 0))` and
  `~ I(y * w)`, with a vector `w` in R, gave wrong numbers without a warning
  when the database returned the rows in another order. They are now errors,
  also in the response, `weights`, `offset` and `subset` of
  `design_matrices()`: store `w` in a column of the table. Lookups and
  parameters still work, such as `y %in% v`, `v[g]` or `cut(y, breaks = v)`.
* Variables of a remote design that R evaluates are now those of
  `model.matrix()`. A function of the whole column, such as `x - mean(x)`,
  `rank(x)` or `cut(x, 4)`, was computed on each batch of 250,000 rows, which
  gave wrong coefficients on larger tables; it now sees every row. Rows where
  an input is missing are kept when the expression has a value there, as in
  `ifelse(is.na(x), 0, x)`. `C(g, contr.sum)` and other contrasts given in the
  formula are used instead of being replaced by treatment contrasts, and
  `factor(g)` drops the unused levels of an ENUM column. With `subset`, the
  expression is evaluated before rows are selected, as in `lm()`.
* These variables take 2 to 10 times less time on a table with many columns:
  only the columns that they use go through R. Other columns of the table keep
  their type, where large integer keys used to be rounded. The temporary
  tables are dropped once nothing uses them.
* `with(D, expr)` returns the number for an expression with one value, such as
  `median(x)`. It translates `%in%`, `plogis()` and comparisons of dates, such
  as `day > "2020-01-31"`, to SQL, and so does `subset` for dates. A logical
  value computed in R now selects rows in `D[i, ]`.
  `nchar()` and other functions with no SQL translation no longer return
  numbers unrelated to the data.
* `plogis()` works on remote columns inside `design_fuse()`.
* A DuckDB view that draws a sample or calls a random function is now an
  error for a remote design, because each product would read other rows. So is
  a product that counts another number of rows than an earlier one.
* A misspelt variable in the formula of a remote design gives "object 'x' not
  found" instead of an error of the SQL parser.
* DuckDB and SQLite now distinguish text factor levels and named group keys
  by value even when the source column has case-insensitive collation.
* `design_fuse(xtx = crossprod(D), means = design_statistic(D, "mean", by = g), ...)` computes any named operations with fewer scans of a database: those on the same rows share a query, in which each sum appears once. An expression can use the results of earlier ones by name, such as `b = solve(xtx, xty)`.
* `design_statistic(x, "mean", by = g)` of remote columns is one query instead of two, 10 to 20% faster on 10 million rows.
* `design_matrix(formula, con, table = )` accepts DBI connections to
  PostgreSQL, MySQL, MariaDB, SQLite, Spark, Trino, Athena and BigQuery, in
  addition to DuckDB. The SQL for BigQuery has not been run on a server. SQL
  Server is not supported.
* On SQLite, a column without a declared type, such as an expression in a view
  or in `CREATE TABLE AS`, is now numeric or text according to its first
  value, as in Python. It was read as logical, and `crossprod()` was wrong or
  stopped.
* On these databases an expression now gives the value it has in DuckDB: a
  quotient of whole numbers has its decimals, `log()` in SQL has base 10,
  and a division by zero is infinite (an error in MySQL and MariaDB) instead
  of a missing value that drops the row. A sum that overflows or is undefined
  is no longer an ordinary number in SQLite, MySQL and MariaDB. Factors and
  groups of `CHAR(n)`, `UUID` and `CITEXT` columns of PostgreSQL, and text
  with backslashes, are no longer lost.
* A factor level that enters the table after a remote design has read its
  levels is an error. Its rows used to be left out of the products.
* The columns of a remote design have the matrix algebra of a matrix in
  memory: `crossprod(Z)`, `crossprod(Z, w * Z)`, `crossprod(Z, D)`,
  `Z %*% B`, `t(Z) %*% X`, `tcrossprod(Z, B)`, `colSums(Z)`, `colMeans(Z)`
  and `rowMeans(Z)`, with the same column names.
* `cbind()` accepts designs, alone or with columns, and names the columns of
  a remote result. It used to return a meaningless list for a design in
  memory. `cbind()` of a grouping is now an error.
* `D - Z` and `D + Z` accept columns, such as `D - g %*% means`.
* Write related operations inside `design_fuse()`. It shares weighted
  crossproducts, multiple responses and paired predictions with
  `quadratic_diagonal()`. Use `gram_diagonal()` for column sums of squares.
  These operations replace `design_products()`.
* `gram_operator()` caches the layout of a local design across weight
  changes. Set `cells = FALSE` on the operator to disable cross-factor
  summaries. The separate `design_prepare()` step has been removed.
* Write loss and derivative expressions inside `design_fuse()` for tiled
  evaluation. For custom batch functions, use `design_reduce()`. The
  `row_kernel()` and product loss callback interfaces have been removed.
* For differences of predictions, use `quadratic_diagonal(D1 - D0, V)`
  in place of `bilinear_diagonal()`.
* `crossprod(D, weights = w)` is exactly symmetric for weights near `1e200`, and
  an entry is no longer infinite where only `w * x` is too large.
`crossprod(X, Y)` for two different designs, with or without weights or scales, sums by cell as `crossprod(X)` does: 3 to 10 times faster at 200,000 rows.
`design_statistic()` computes `"var"` and `"sd"` in double arithmetic with compensated sums, the same on every platform and in Python, up to 1.7 times faster on sorted rows. `"sd"` no longer overflows or underflows when the squares of the values do.
By default, XtX uses no more threads than the CPU limit of a container allows (Linux), unless `OMP_NUM_THREADS` is set: `crossprod()` took 1.7 times as long, and `X %*% b` 3 times, with a limit of 2 CPUs on 16 processors.
`quadratic_diagonal()` of a matrix, or of a design made from one, is about 1.6 times faster.
`crossprod()` is 3 to 6 times faster with many factors of two levels or logical variables, about 3 times faster on rows sorted by a factor, and 1.3 to 3 times faster for up to 32 numeric columns, alone or with factors, without weights.
`design_statistic()` computes `"var"` and `"sd"` of values near the largest double in any order of the rows: `sd` of 0, 1e308 and 1e308 could be `Inf`.
* `options(xtx.threads = )` keeps its number after a call that puts OpenMP on one thread for the
  rest of the session, as `mgcv::gam()` does. The default still follows that limit.

# XtX 0.0.1.7

* `design_products()` computes selected products together, including
  predictions and their variances, weighted crossproducts, and a loss
  and its derivatives. It replaces `augmented_gram()` and the development
  interface `design_eval()`. Request `c("xtwx", "xtwy", "ytwy")` for the
  weighted moments. Compute the centered total sum of squares separately.
* `row_kernel()` supplies Gaussian, logit, Poisson and Huber losses.
  `design_prepare()` reuses a design across evaluations and
  `gram_operator()` applies a weighted Gram without forming it.
* `design_reduce()` combines batch results from readers, Arrow, DuckDB
  and Parquet.
* Products of designs with numeric columns are much faster with OpenBLAS. It
  now runs on one thread while the threads of XtX split the rows. Before,
  every one of them could start the threads of OpenBLAS for each block of
  rows, as with the `libopenblas0-pthread` of Debian and Ubuntu. Apple's
  Accelerate is also kept to one thread there, since macOS 15.
* Predictions with their variances, and the variances alone, also keep
  OpenBLAS to one thread with `options(xtx.threads = 1)`. They are much
  faster, except for designs with hundreds of numeric columns, which can be
  slower. `?XtX` describes the threads of the BLAS.

# XtX 0.0.1.1

* `design_matrices()` returns the design matrix of a formula with the
  response, weights and offset of the same rows.
* In a forked process, such as a worker of `parallel::mclapply()`, XtX uses
  one thread. Before, a worker could hang forever when the parent process had
  already used several threads.
* Faster `crossprod()`, products `X %*% b` and `gram_diagonal()` for designs
  with factors. `gram_diagonal()` and some weighted cross-products can differ
  from those of earlier versions in the last digits.

# XtX 0.0.1

* First release.
* `design_matrix()` builds model matrices identical, bit for bit, to those
  of `stats::model.matrix()`, with a multi-threaded fill and reusable plans
  for new data.
* Products with the design without forming the dense matrix: `%*%`,
  `crossprod()`, `colSums()`, `augmented_gram()`, `gram_diagonal()`,
  `quadratic_diagonal()`, `bilinear_diagonal()`, and QR decompositions with
  their `qr.*()` methods.
* Groupings and grouped statistics: `design_groups()`, `design_statistic()`.
* `design_finite()` finds the rows with non-finite values.
* Remote designs on a 'DuckDB' table or view, or 'Parquet' files.
