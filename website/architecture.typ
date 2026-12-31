#import "/.calepin/calepin.typ" as calepin
#import "/site_diagrams.typ": site-diagram
#show: calepin.document

#set document(title: [Architecture])
#metadata((title: "Architecture")) <website-metadata>

#calepin.setup(echo: true, eval: false)

#title()

This page describes how `XtX` is built, for readers who want to know where a result comes from or where to look in the source. File names refer to the #link("https://github.com/vincentarelbundock/XtX")[repository]: the R package is in `r/`, the Python package in `python/`, and the C kernels they share in `c/`.

= Overview

A model matrix is highly redundant. A factor with 1,000 levels fills 999 columns, but each row holds one integer code. The package keeps that compact description (factor codes, numeric variables, contrast matrices and the layout of the columns) and computes with it.

Three choices follow:

+ *A design is a description of the matrix.* The dense matrix is built only by `as.matrix()`, and then it is identical to the result of `model.matrix()`.
+ *Products are sums over rows.* $X'X$, $X'y$, column sums and grouped sums are computed from codes and numbers, without the dense matrix.
+ *Direct products can run where the rows live.* In memory XtX runs C kernels. For database tables and Parquet files it generates SQL. Functions of rows that SQL cannot compute need local rows, which `design_reduce()` supplies in batches.

= Layers

#table(
  columns: (auto, 1fr, auto),
  [*Layer*], [*Role*], [*Source*],
  [Frame and plan], [R's own model frame, and what new data must reuse: transformations, levels, contrasts], [`r/R/frame.R`, `r/R/prep.R`, `r/R/plan.R`, `r/R/parts.R`],
  [Design], [Checks, contrasts and column names as in R. The dense fill.], [`r/R/design_matrix.R`, `r/src/modelmatrix.c`],
  [Kernels], [Products with a design in memory, from codes and numbers. The C core is shared with Python; the R files wrap it.], [`r/R/algebra.R`, `r/R/structured.R`, `c/src/structured.c`, `c/src/gsum.c`, `c/src/contract.c`, `c/src/rows.c`, `r/src/structured.c`, `r/src/kernels.c`],
  [Fused operations], [Graph evaluation, row losses and tiled reductions], [`r/R/graph.R`, `r/R/graph_plan.R`, `r/R/reduce.R`, `r/R/gram_operator.R`, `r/src/tiles.c`, `c/src/plan.c`, `c/src/tiles.c`, `c/src/cells.c`; Python: `python/src/XtX/_graph.py`, `_plan.py`, `_reduce.py`, `_gram_operator.py`],
  [Primitives], [The operations on designs and columns, with a method in memory and a remote method], [`r/R/primitives.R`, `r/R/primitives_lookup.R`],
  [Columns and groupings], [`with()`, `within()`, the column type, groupings and their algebra], [`r/R/with.R`, `r/R/column.R`, `r/R/columns_public.R`, `r/R/replace.R`, `r/R/groups_public.R`, `r/R/group_codes.R`, `c/src/keys.c`, `c/src/groups.c`, `r/src/fe.c`],
  [Remote], [Designs over database tables, views and Parquet files. The SQL engine.], [`r/R/remote.R`, `r/R/remote_sql.R`, `r/R/remote_generate.R`, `r/R/remote_resolve.R`, `r/R/dialects.R`, `c/src/sql.c`, `c/src/dialect.c`, `c/src/assemble.c`, `r/src/sqlglue.c`, `r/src/remote.c`; Python: `python/src/XtX/_remote.py`, `_remote_columns.py`, `_remote_source.py`, `_remote_dialects.py`],
  [Least squares], [`qr()` of a design, and exact centering], [`r/R/qr.R`, `c/src/chol.c`; Python: `python/src/XtX/_qr.py`, `_qr_remote.py`],
)

= Designs

*Preparation.* `model.matrix()` and `model.frame()` do a good deal of work in R before they reach C: non-standard evaluation, character columns turned into factors, contrasts, `xlev`, `na.action`. The package does not copy this code. The first design runs the installed `stats:::model.matrix.default()`, whatever its text, in an environment where its call to C returns what the C routine would have received (`r/R/prep.R`). A check on a small example confirms this. If it fails, a warning says so, and a design made from a formula is a dense matrix. `model.frame.default()` is patched at its first use, to avoid copies of the data (`r/R/frame.R`). If the installed code is not the code the patch was written for, the function of stats is used instead.

*Setup and fill.* R's C routine `modelmatrix()` is ported and split in two (`r/src/modelmatrix.c`). `xtx_setup()` performs every check, evaluates the contrasts, emits the warnings and computes the column names, in the order of R. `xtx_fill()` allocates the matrix, and `xtx_core_fill()`, which Python uses too, fills it in R's order of multiplication. A design is the result of the setup plus the variables. Every kernel takes that object, and one function reads and checks it (`xtx_read_design()` in R, `_core.Design` in Python).

The fill performs the same floating point operations as R, cell by cell. Only the order in which rows are visited changes. This is why `as.matrix(D)` is identical to `model.matrix()`, including `NA`, `NaN`, `Inf` and the sign of zero.

*Plans.* A plan keeps what a design fixes for later data: the terms, the transformations that depend on the data (`poly()`, `ns()`, `scale()`) with their training parameters, the factor levels and the contrasts (`r/R/plan.R`). `design_matrix(plan, data)` applies it to new rows. Remote designs carry a plan too. A generic, #link("reference/r/design_parts.html")[`design_parts()`], extracts these parts from a fitted model (`r/R/parts.R`). Only a model whose own class, the first element of `class(fit)`, has a method is accepted. Another package can add methods.

*Python.* formulaic builds a model matrix in three steps: it evaluates each factor of the formula, decides which categorical factors lose a level so that the matrix is structurally full rank, and multiplies the encoded factors of each term column by column. The Python package is a formulaic materializer: formulaic's own code runs the first two steps, and XtX replaces the third (`python/src/XtX/_formulaic.py`). A numeric factor gives its encoded columns. A categorical factor gives integer codes and a small table: the encoded row of each level, given by formulaic's own contrast object, so that its entries are those formulaic puts in the matrix, whatever the contrasts. The dense fill multiplies the factors of each term in the order formulaic does (the factors with several columns, then the product of those with one column), which is why `np.asarray(D)` is identical bit for bit. The numeric columns are float64, so interactions of narrow integer or `float32` variables are computed in float64, deliberately, where formulaic computes them in the narrow dtype (and can wrap around or round). A term that formulaic scales by a constant, `hashed()`, and a factor with an encoder of its own are not described in this way; such a design wraps formulaic's dense matrix.

= Products

Write `crossprod(X, X * w)` in R or `X.T @ (w[:, None] * X)` in Python for $X' W X$. Both forms scale the rows of the right operand and allow signed weights. For a dense design in the safe numerical range, the shared C kernel scales a block of columns at a time, multiplies with BLAS and mirrors the upper triangle to give an exactly symmetric result.

Take term $t$ of the design. On row $i$, let $F_t (i)$ be the combined level of its factors, $N_t (i)$ the product of its numeric variables, and $C_t$ the Kronecker product of the contrast matrices of its factors, with one row per combined level. The columns of the term are

$ X_t [i, dot] = N_t (i) thin C_t [F_t (i), dot]. $

A product with the design then separates in two parts: a sum over rows, which involves only codes and numbers, and a small dense product with the $C_t$. For two terms $s$ and $t$,

$ (X' W X)_(s t) = C_s ' M_(s t) C_t, quad M_(s t) [a, b] = sum_(i : F_s (i) = a, thin F_t (i) = b) w_i N_s (i) N_t (i). $

$M_(s t)$ is a weighted crosstab. In memory it is one pass over the rows in C. In a database it is a `GROUP BY` over the factors of the two terms, or over all the factors of the design when they have few cells, which are then added up. $X' W y$ and column sums have the same form with one term.

In memory there are two sets of kernels:

#table(
  columns: (auto, 1fr, auto),
  [*Kernels*], [*Used when*], [*Source*],
  [Structured], [Every input is finite and no product can overflow. They use the factorization above, and agree with the dense computation up to rounding.], [`c/src/structured.c`, `c/src/gsum.c`, `c/src/contract.c`],
  [Row], [Every other case, and Jacobians that combine the rows of two designs. They list the columns of each row that can be non-zero, with values computed in the order of the dense fill of the host (R's or formulaic's), so that `0 * Inf` is `NaN` where the dense matrix has it.], [`c/src/rows.c`, `r/src/kernels.c`],
)

Both packages use the row kernels: in Python, a design with a value that is not finite, or so large that a product could overflow, goes through them too.

*Repeated rows.* Rows with the same factor codes and the same numeric values give the same row of the design. When a design has far fewer such patterns than rows, the kernels of the R package compute once per pattern (`c/src/groups.c`, `r/R/algebra.R`, option `xtx.dedup`). Those of the Python package do not.

*Threads.* The dense fill and the kernels can run on several threads (`options(xtx.threads = )` in R, `XtX.options(threads=)` in Python). The default is half of the available threads, or fewer in a container whose CPU limit is lower.

The diagram follows $X' W X$ through these choices, in the order in which `crossprod()` makes them (`r/R/algebra.R`; `r/R/remote.R` for a remote design). $X' y$, $X B$ and grouped sums try the same kernels in the same order.

#site-diagram("crossprod")

The calls are listed in #link("operations.html#products-and-sums")[R and Python side by side], and timed in #link("performance.html")[Performance].

== Fused operations

#link("fused-operations.html")[`design_fuse()`] records dependencies between operations on designs and evaluates the requested results. For example, a logistic regression step can share the predictor between a gradient and a Hessian.

On supported local designs, a `design_fuse()` block can evaluate a predictor, row arithmetic, two crossproducts and an optional scalar sum together. The packages translate supported operations into instructions for the shared C evaluator. It computes a block of rows at a time and accumulates the products without returning full predictor and weight vectors. Expressions that need those vectors as outputs can use the ordinary graph operations.

For remote designs, `design_fuse()` evaluates each ready operation until it asks the database for a sum. That query waits, and the next operation is evaluated, until none is left. An operation that uses the result of another starts when that result is there (`r/R/fuse.R`, `python/src/XtX/_fuse.py`). The core then reads the waiting statements (`c/src/fuse.c`). It puts together those with the same source and the same filter, numbers their expressions so that a sum that appears twice is computed once, and says which columns each operation reads. Factors with at most 10,000 cells together share a statement, and the host adds the cells up for each operation. Operations with more cells share one only if they need the same groups: else each keeps its own statement, because DuckDB would compute every sum for every group. A statement that does not have the form of the package's own sums is sent as it is.

The installed header `xtx_tiles.h` provides `xtx_tile_evaluator()` for native callers. Its callback receives a zero-based starting row, a tile of predictors, optional quadratic forms and buffers for the requested derivatives. The callback returns a sum over the tile. It must be safe to run on worker threads and must avoid the R API. The caller handles unsupported layouts and chooses the optimization steps.

= Shared C core

The kernels are plain C, shared by the R and Python packages: `c/include/xtx_core.h` and `c/src/`. They include no R or Python header. A host describes a design to them as a list of terms, each with the integer codes and contrast matrix of its factors and the columns of its numeric variables, and provides the few services they need, the "host hooks": scratch memory freed when the call returns, errors, and a few routines of BLAS and LAPACK.

#table(
  columns: (auto, 1fr),
  [*File*], [*Holds*],
  [`tiles.c`], [Tiled products and reductions of row losses and their derivatives],
  [`structured.c`], [The structured kernels: sums of the numeric products within factor levels (the moments), the dense fill, and the checks that decide whether they apply. Scale folding, response moments (`xtx_core_moments()`), product range checks and QR response scaling],
  [`contract.c`], [Contraction of the moments with the contrasts, one Kronecker mode at a time: $X' Y$, $X B$, $"diag"(X V X')$ and grouped sums as finished products],
  [`rows.c`], [Row-entry kernels for designs the structured kernels decline, in the order of the host's dense fill; selected quadratic forms, repeated coefficient sums, Gram block selection, stable grouping of row positions, and the Gram diagonal (`xtx_rows_gram_diag()`)],
  [`gsum.c`], [Grouped sums of the moments, for every grouping at once],
  [`keys.c`], [The groups of a key: how each variable is coded, the order of the levels, and new data among known levels],
  [`groups.c`], [Groupings: validation of codes, grouped sums, crosstabs, lookups, nesting, and the groups of identical rows],
  [`chol.c`], [Pivoted Cholesky with the limited pivoting of `lm()`, column norms, centering transformations, QR rank checks, the factor of badly conditioned columns, and coefficient refinement],
  [`cells.c`], [Weighted moments of the observed combinations of factor levels: the state of `gram_operator()`],
  [`fuse.c`], [Statements of remote designs as fewer, each sum once (`design_fuse()`)],
  [`plan.c`], [The plan of a `design_fuse()` block: what to run, in what order and in which pass over the rows],
  [`sql.c`], [The SQL generator of remote designs, in the SQL of DuckDB: from a description of the terms, the base and scan statements, one `GROUP BY` of all the factors or `GROUPING SETS` under a cap on the cells, identifier quoting and the keys of the results],
  [`sqltext.c`], [The SQL of the columns and statistics of a remote design: functions, comparisons, and statistics by group. The packages ask for a text by name (`xtx_sql_text()`)],
  [`dialect.c`], [The statements in the SQL of other databases],
  [`assemble.c`], [The products of a remote design from the sums a scan returns: $X' W X$, $X' y$ and column sums, per pair of terms through the contraction of `contract.c` when the table of cells is small, else cell by cell; the rules for missing values],
)

#table(
  columns: (auto, 1fr, auto),
  [*Host*], [*Hooks*], [*Source*],
  [R], [`R_alloc()`, `Rf_error()`, R's BLAS. The terms come from R's set-up list.], [`r/src/host.c`, `r/src/structured.c`],
  [Python], [A per-thread arena, `longjmp()` to the wrapper (which raises), SciPy's BLAS. The terms come from formulaic's scoped terms.], [`python/src/XtX/_core.c`, `python/src/XtX/_formulaic.py`],
)

The work-splitting rules (`xtx_reduce_threads()`, `xtx_chunk_start()`) are in the core header, so both packages split a product the same way and give the same results for a given number of threads. While the threads split the rows, the BLAS call on each block runs on one thread (`xtx_blas_begin()`): the core sets this for a BLAS with OpenMP threads, and the hosts for an OpenBLAS with threads of its own (SciPy's wheels, `libopenblas0-pthread` on Debian and Ubuntu) and for Apple's Accelerate since macOS 15, whose setting belongs to each thread and changes around each BLAS call (`c/include/xtx_accelerate.h`). The hosts describe the available representations and compute products using their own BLAS and LAPACK libraries. The core decides when a selected Gram block warrants a full product and partitions the rows for large groups. For QR, it checks the diagonal of the Gram matrix, evaluates suspect columns using norms measured by the host, and checks each refinement step for convergence. The shared tests in `r/inst/golden` use exact comparisons for arithmetic controlled by the core and tolerances where the libraries can differ.

Each package must build from its own directory, so `r/src/core/` and `python/src/XtX/core/` are copies of `c/`, made by `make sync` at the root of the repository and committed. `make sync-check` fails when a copy differs from `c/`, and the pre-commit hook (`make hooks`) refuses a commit that stages them out of step. Edit the files in `c/` only. See `CONTRIBUTING.md`.

= Out-of-core data

A remote design is made from the table or view of a database, or from Parquet files, which DuckDB reads. The rows stay there. Statements are written for DuckDB, and `c/src/dialect.c` translates them just before they are sent to another database. How to use it is in #link("out-of-core.html")[Out-of-core data].

== Primitives

`r/R/primitives.R` defines a small set of operations on a *design* and on *columns*. A column holds one value per row of a design.

#table(
  columns: (auto, 1fr, 1fr),
  [], [*In memory*], [*Remote*],
  [Design], [Class `xtx_matrix`], [Class `xtx_remote`: a source, a plan, and how to compute each variable in SQL],
  [Column], [Numeric vector or matrix], [Class `xtx_column`, made by `with()` and products: SQL expressions over the rows of the design],
  [Method], [C kernels], [SQL sent to the database],
)

The calls are listed in #link("operations.html")[R and Python side by side].

== Columns

The remote column is lazy. Arithmetic on it builds SQL, and nothing runs until values or a sum are asked for. `D %*% b` returns a column on a remote design and a vector in memory, so the same expression works on both.

An operation that reads rows takes all its columns at once and sends one statement. For example, `sum()` of several columns is one query. Columns combine when they come from the same design. The functions on columns are in `r/R/with.R`, `r/R/column.R` and `r/R/columns_public.R`. `with(D, expr)` evaluates the expression with the columns of the data bound to remote columns and `ifelse()`, `pmin()`, `pmax()` and the distribution functions bound to their SQL versions; an expression without a translation is evaluated in R into a temporary table.

== Groupings

A grouping assigns an integer code to each row (`r/R/groups_public.R`). In memory the codes come from one pass in C. Remotely a statistic is one `GROUP BY` statement on the key, and the package sorts the rows that come back. `g %*% values` joins the levels and their values to the rows, in DuckDB through a temporary table.

#table(
  columns: (auto, 1fr),
  [*Function*], [*Result*],
  [`design_groups(D, key)`], [The codes, the number of groups and the levels],
  [`design_statistic(x, "sum", by = g)`], [Sums of a design or of columns within groups: one `GROUP BY` remotely, one pass in C in memory],
  [`crossprod(g, x)`], [The same sums: a grouping is the indicator matrix of its groups],
  [`crossprod(g1, w * g2)`], [A sparse matrix of weighted counts for each pair of groups],
  [`g %*% values`], [The column `values[codes]`],
)

See #link("operations.html#groups")[Groups].

== SQL engine

For a remote design, the sums of a term, or of a pair of terms for $X' W X$, are `GROUP BY` aggregates over the factor columns. When all the factors have at most 10,000 cells together, one `GROUP BY` of all of them gives the sums by cell, and the core adds the cells up for each pair of terms. With more, one statement has a grouping set for each pair (`GROUP BY GROUPING SETS`), or a few statements do under a cap on the cells. The statements are written by the core (`c/src/sql.c`) from a description of the terms that each package builds from its own formula machinery, so R and Python send the same SQL for the same description. The core also applies the contrasts $C_t$ to the sums that come back (`c/src/assemble.c`): per pair of terms, through the same contraction as the kernels in memory when the table of the pair's cells is small, otherwise cell by cell, so that client memory follows the cells returned and not the product of the levels. Everything that touches rows (reading, expressions, the filter of missing values, the products and the sums) stays in the database.

What comes back is bounded by the cells of the terms involved. It does not grow with the number of rows.

The scan also counts the rows with a value too large or too small for a plain product of doubles. When there are any, the statement runs again with slower products that keep these values.

A variable that SQL cannot compute, such as a call to an R function with no translation, is evaluated in R once, on whole columns, into a temporary table. It is then a column like any other. Only the R package does this, and only with DuckDB.

== Compression

When the data have few patterns, a block can also group by the numeric variables of the design: `design_fuse(compress = TRUE)` in R, `design_fuse(compress=True)` in Python. It returns each cell with its number of rows and the sums of the weights and responses, and the products are computed in memory from the cells. The option `xtx.remote_compress_max` (`remote_compress_max` in Python) sets the most cells, one million by default.

== Trusted input

Some inputs are code, run with the rights of the R or Python session and of the database connection. Others are names or data, which are never run. Only code you trust may be passed where code is expected.

#table(
  columns: (auto, 1fr, 1fr),
  [*Input*], [*R*], [*Python*],
  [Formulas], [R code. In memory it is evaluated as `model.frame()` does. Remotely it is translated to SQL from a fixed list of functions, or else evaluated in R.], [Python code. In memory formulaic evaluates it with `eval()`. Remotely it is translated to SQL from a fixed list (`+ - * / **`, `log`, `exp`, `sqrt`, `abs`, `I()`, `C()`) and is never evaluated in Python.],
  [`with(D, expr)`, `within()`], [R code, translated or evaluated in R like a formula], [`D.column(expr)`: translated like a formula, or else used as SQL text],
  [SQL expressions], [`DBI::SQL()` objects only: `DBI::SQL("x > 0")`], [A string that is neither a column nor a single name (weights, `by`, `z`, `y` of `D.T @ y`, and `D.column()` when it has no translation)],
  [Names], [Strings: columns (`"w" * D`, `by = "g"`, `keep =`), `table =` (or a `DBI::Id()`)], [A string that is the exact name of a column, `table =`, `keep =`],
  [Data], [Values and levels], [Values and levels],
)

Names are always quoted as SQL identifiers (`c/include/xtx_sbuf.h`, `quote_into()`): a name with double quotes, semicolons, spaces, keywords, backticks or non-ASCII characters refers to that column and is never read as SQL. In a formula such a name is written in backticks, in R and in Python. Python refuses a name or SQL text with an embedded NUL character, which the C core cannot pass on. Levels become SQL string constants, with single quotes doubled. Parquet paths become string constants in the same way.

In Python a string is a column if a column has exactly that name. Any other string is SQL, except a single name (`str.isidentifier()`): it is an error that says that there is no such column, so a misspelt name is not run as SQL. In R a string is always a name, and SQL must be marked with `DBI::SQL()`.

XtX adds columns of its own to the queries it writes, with names that start with `__xtx_` or `xtx_` (products `D %*% b`, computed columns, lookups, values evaluated in R, the scale of `as.matrix(w * D)`). These names are chosen so that no column of the data starts with them. Of two columns with the same name, DuckDB reads the first, so a clash would go unnoticed. Data columns with names such as `__xtx_g` or `__xtx_w` work like any other column, with one exception: in R, `keep =` refuses columns whose names start with `__xtx_`, because a design's data can hold columns XtX stored there under such names. The tests `r/inst/tinytest/test_remote_hostile.R` and `python/tests/test_remote_hostile.py` check this.

= Least squares

`qr()` of a design decomposes $X P = Q R$ without the dense $X$ or the $n times p$ matrix $Q$ (`r/R/qr.R`; in Python `XtX.qr()`, `python/src/XtX/_qr.py`). The core takes all decisions for both packages (`xtx_qr_factor()` and `xtx_qr_solve()` in `c/src/chol.c`). It asks the package for the products that it needs, such as $X'X$ or $X' (X W)$ for a matrix $W$, which R or Python computes in memory or in the database.

- $R$ is the Cholesky factor of $X'X$, from `crossprod()`. The Cholesky factor loses digits with $kappa^2$, the squared condition number, where a Householder QR loses them with $kappa$. When the estimated $kappa^2$ exceeds $10^8$, passes over the rows restore them. With $Z = X R^(-1)$, whose columns are nearly orthonormal, $Z' Z = C' C$ gives the corrected factor $C R$. This is a second Cholesky QR. The pass computes $X' Z$ only for the columns that $X'X$ cannot factor, which are few: one of two nearly equal variables, but none of the 500 levels of a factor beside them. One or two passes are enough.
- Columns are pivoted with the rule of `lm()`. Columns close to the tolerance are checked against the data, because $X'X$ alone is not accurate enough to judge them. When one of them is independent, the passes give the factor of all columns, and the rule is applied to it.
- Coefficients solve the normal equations. They are then refined from the residuals $y - X b$. Each step costs one $X b$ and one $X' r$. For a remote design, $X' r$ comes from the sums already computed, $X' y - X' X b$. When the estimated $kappa^2$ exceeds $10^6$, these sums have lost too many digits, and each step reads the rows, usually once or twice.
- Numeric variables far from zero are centered when that is an exact linear transform of the design. This keeps $X'X$ accurate. Remote designs are centered whenever possible, with constants from a sample of 2,000 rows. Designs in memory are centered only when $X'X$ is badly conditioned. A design made from a numeric matrix is centered only when its first column is all ones.

The cost is a few passes over the rows, and memory of order $p^2$. On a database, `qr()` sends one query for the sample of the numeric variables, if there are any, one for $X'X$, two when columns are close to the tolerance, and one for each pass that corrects $R$. The result works with `qr.coef()`, `qr.fitted()`, `qr.resid()` and `solve()`.

= Operations and representations

A design can be built in several ways. It can be dense (wrapping a numeric matrix, or a term the structure does not describe), or structured (made from a formula). In memory it can also be one of these: rows scaled by a vector (`s * D`), a subset of rows (`D[i, ]`), a subset of columns (`D[, j]`), or a combination of two designs (`D1 - D0`). On a remote design, the rows can be scaled or filtered. The two tables below list, for each operation and each representation, the path the code takes in R and in Python. They were derived from the source (`r/R/algebra.R`, `r/R/primitives.R`, `r/R/subcols.R`, `r/R/remote.R`; `python/src/XtX/_design.py`, `_algebra.py`, `_qr.py`, `_remote*.py`), not from the documentation. When the packages differ, the cell gives R, then Python.

Abbreviations:
- S: the structured kernels. They run only when every variable is finite and far from overflow (`xtx_struct_ok()`, `Design.structured`), when the operand (coefficients, response, weights, $V$) is finite and within about $10^(plus.minus 100)$, and, in R, when no term has more than 32 factors.
- Rk: the row kernels (`c/src/rows.c`). In R they also group identical rows (`xtx.dedup`).
- J: the joint-row kernels of a combination. Two rows are added before any product. The kernels leave out the terms that have the same values in both designs, whose entries are all 0 (`needed_terms()` in `c/src/rows.c`), and the terms without a selected column.
- Dn: dense blocks of rows. In R this is `as.matrix()` and base R.
- "as plain": the operation on a row subset is that of a new design, dense or structured.
- "—": not supported (an error).

== In memory

#table(
  columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
  [*Operation*], [*Dense*], [*Structured*], [*Scaled rows*], [*Row subset*], [*Column subset*], [*`D1 - D0`*],
  [$X b$], [Dn. R: a C kernel when scaled], [S, else Rk], [S, then times $s$; else Rk with $s$], [as plain], [the parent's product, with $b$ padded by zeros. Rows where an omitted column is not finite are redone from dense rows], [J],
  [$X' y$], [Dn], [S, else Rk], [S with $s y$; else Rk], [as plain], [the parent's product, then the columns], [J],
  [$X' W X$], [`xtx_dense_weighted()` for safe inputs, otherwise Dn or Rk], [S, else Rk. R: a numeric kernel for designs without factors], [S with weights $s^2 w$; else Rk], [as plain], [blocks $X[, I]' W X[, J]$: Rk on the selected columns (`xtx_rows_gram_sel()`) when the block contains at most $p^2 / 16$ entries or its own product is not S; else the parent's $p times p$ product, then the columns], [J],
  [$X' W Z$, two designs], [R: Dn. Py: Rk], [R: the numeric kernel without factors ($n >= 256$, 8 columns or more), else Rk. Py: Rk], [Rk with the scales], [as plain], [Rk on the selected columns], [J],
  [`crossprod(by =)`], [R: Dn by group. Py: Rk], [Rk with the group codes, one pass (R: identical rows of a group grouped); groups averaging 2,048 rows or more: S of each group's rows], [Rk with $s$], [as plain], [Rk on the selected columns], [J with the group codes],
  [sums, means], [Dn], [S ($X' 1$), else Rk], [as $X' s$], [as plain], [the parent's sums, then the columns], [J],
  [`quadratic_diagonal`], [Dn], [S tables (under $2^23$ cells, $V$ in range, result finite; not for wide sparse rows with a symmetric $V$), else Rk], [S times $s^2$; else Rk], [as plain], [selected entries, combining repeats when safe and using BLAS panels for wide dense selections], [J],
  [`gram_diagonal`], [R: Dn. Py: Rk (one numeric term)], [Rk], [Rk, the scaled entries squared], [as plain], [the parent's, then the columns], [J],
  [`design_statistic(by =)`], [R: C grouped sums. Py: Dn], [S grouped sums, else Rk with the codes], [$s$ as a weight, then S or Rk], [as plain], [the parent's, then the columns], [R: S per design, summed (one grouping only; a list of groupings is an error). Py: J],
  [Least squares moments], [`design_fuse()` with weighted products], [S on $[X, z]$ where supported], [separate products], [as plain], [separate products], [separate products. R can use J],
  [`qr`], [Cholesky of $X'X$; centered (R and Py) when the first column is all ones, the rank is at least 2 and the estimated $kappa^2$ exceeds $10^6$], [Cholesky of $X'X$, centered when exact. Squares out of range: R a dense QR, Py columns scaled by powers of two (formed densely)], [as structured, with the scale], [as plain], [R: Cholesky, never centered. Py: dense], [R: Cholesky of the J product, never centered. Py: dense],
  [dense, sparse], [the stored matrix], [C fill; sparse from the row entries (Rk)], [R: J kernels. Py: fill times $s$], [as plain], [R: fill of the columns; sparse from the parent. Py: dense by blocks; no `to_sparse()`], [J. Py: no `to_sparse()`],
  [row subset], [rows copied], [the variables subset (a new design)], [the scale subset too], [composes], [rows of the parent], [rows of each design],
  [column subset], [a column subset (R `xtx_sub`, Py `DesignColumns`)], [same], [same], [same], [composes], [same],
  [`design_finite`], [a scan], [R: exact through $X' 1$ when S applies, else a bound on the variables. Py: true when S applies, else Rk], [R: the bound times $max |s|$. Py: Dn], [as plain], [finite rows of the parent, then dense rows], [R: sum of the designs' bounds. Py: J],
)

== Remote

#table(
  columns: (auto, 1fr, 1fr, 1fr),
  [*Operation*], [*Plain*], [*Scaled*], [*Filtered*],
  [$X b$], [a lazy SQL column], [the column times the scale], [as plain],
  [$X' y$], [SQL `GROUP BY` on the cells of the terms], [the scale as a weight], [as plain],
  [$X' W X$], [SQL `GROUP BY`], [weights $s_x s_y w$], [as plain],
  [sums, means], [SQL], [the scale as a weight], [as plain],
  [`quadratic_diagonal`], [a lazy column, from the eigendecomposition of $(V + V')/2$], [the scale before squaring], [as plain],
  [`gram_diagonal`], [SQL `GROUP BY` (the column sums of the squared parts and contrasts)], [weights $s^2 w$], [as plain],
  [`design_statistic(by =)`], [SQL `GROUP BY`. `by` is a column name, SQL or a grouping. A vector of values is an error], [R: yes. Py: —, use `weights=`], [as plain],
  [Least squares moments], [`design_fuse()` with SQL for the requested crossproducts], [R applies the scale once in $X' W y$, twice in $X' W X$ and never in $y' W y$], [as plain],
  [`qr`], [$X'X$ from SQL, centered by a sample mean], [the scale as a weight], [as plain],
  [dense, sparse], [R: the rows are read, up to `xtx.remote_max_rows`. Py: — (`np.asarray()` and `to_sparse()` raise)], [R: scale applied after reading], [as plain],
  [row subset], [by a predicate only: R `D[SQL, ]`, Py `D.filter()`], [R: keeps the scale. Py: —], [composes],
  [column subset], [R: `xtx_sub` (its `qr()` is not centered; a block of $X' W X$ is the full product at the columns). Py: —], [], [],
  [$X' W Z$ of two designs, `crossprod(by =)`], [—], [], [],
  [`D1 - D0`], [—], [], [],
  [`design_finite`], [— in both, also for a column subset (R: the internal `finite_rows()` gives a SQL column)], [], [],
)

The shared fixtures (`r/inst/golden`) give both packages the same cases. They cover repeated column selections, centered QR, QR rank and response scaling, grouped Gram blocks, and the structured column on its plain products, including $X$, $X'X$, $X'y$, $X b$, `quadratic_diagonal`, column sums, moments and grouped sums. The other cells are tested separately in each language. `test_differential_1.R` to `_4.R` and `test_differential.py` compare every in-memory cell of the first table with a dense reference, on random data. On remote designs they compare $X'X$, $X'W X$, $X'y$, sums, $X b$, `quadratic_diagonal`, `gram_diagonal`, grouped sums, moments and (R) `qr` in three modes: plain, scaled and filtered. `test_remote_qr` compares `qr` on remote designs in both languages with exact solutions (`r/inst/golden/qr_remote.csv`). `test_routes.R` compares many operations, groupings, remote column subsets and `as.matrix()` of a remote design included, with base R: in memory, on DuckDB, and inside `design_fuse()`. Cells with no such test:

- the remote sparse conversion (R);
- groupings and their algebra in Python (`Groups`) on representations other than structured;
- $X' W Z$ of two different designs (tested against dense references in `test_gram_blocks`; `crossprod(by =)` and blocks of columns are in the differential tests).

= Costs

- Only the dense matrix is exact. Products and `qr()` agree with the dense computation up to rounding, not bit for bit.
- Least squares goes through $X'X$, which loses digits on badly conditioned designs. `qr()` restores them from the rows; a solve with `crossprod()` does not. A database adds the products of $X'X$ row by row, so there the loss is larger: for nearly collinear columns, such as a year and its square, use `qr()`, or center the variable.
  In memory, R's `qr()` falls back to the dense decomposition when $X'X$ cannot represent the scale of the columns; Python's rescales the columns by powers of two instead, and undoes the scaling in the results.
- Memory is of order $p^2$ for $X'X$. A design with very many columns is not the intended use.
- Data out of core must be in a #link("out-of-core.html#other-databases")[database that XtX knows], or in Parquet files.
