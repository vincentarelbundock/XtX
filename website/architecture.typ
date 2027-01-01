#import "/.calepin/calepin.typ" as calepin
#import "/site_diagrams.typ": site-diagram
#show: calepin.document

#set document(title: [Architecture])
#metadata((title: "Architecture")) <website-metadata>

#calepin.setup(echo: true, eval: false)

#title()

This page describes how `XtX` is built, for readers who want to know where a result comes from or where to look in the source. In the #link("https://github.com/vincentarelbundock/XtX")[repository], the R package is in `r/`, the Python package in `python/`, and the C kernels they share in `c/`.

= Overview

A model matrix is highly redundant. A factor with 1,000 levels fills 999 columns, but each row holds one integer code. The package keeps that compact description (factor codes, numeric variables, contrast matrices and the layout of the columns) and computes with it.

+ *The design describes the columns.* A formula or a list of blocks fixes their order, factor levels and contrasts. The observations supply the codes and numbers. Owned values can share validation results. Borrowed values can change between calls.
+ *A function describes the calculation.* Use ordinary calls for a single product. For repeated calculations, `design_compile()` records the mathematical operations once. Bind them to the design and request the outputs needed at each call.
+ *The rows determine where the work runs.* In memory, both routes use the C core. For database tables and Parquet files, XtX generates SQL. When an operation needs local rows, `design_reduce()` supplies batches.

= Source guide

The two packages translate their own formulas and supply the same C kernels with columns in the order their users expect. Start in `r/R/` or `python/src/XtX/`.

#table(
  columns: (auto, 1fr, 1fr),
  [*Task*], [*R*], [*Python*],
  [Build a design], [`design_matrix.R`, `blocks.R`], [`_formulaic.py`, `_blocks.py`, `_structure.py`],
  [Bind local data], [`storage.R`, `structured.R`], [`_storage.py`, `_design.py`],
  [Request a product], [`algebra.R`, `row_program.R`], [`_algebra.py`, `_plan.py`],
  [Compile a function], [`prepared_function.R`, `prepared.R`], [`_prepared.py`],
  [Group rows], [`groups_public.R`, `group_codes.R`], [`_groups.py`],
  [Query a database], [`remote_sql.R`, `row_sql.R`], [`_remote.py`, `_row_sql.py`],
  [Factor a design], [`qr.R`], [`_qr.py`, `_qr_remote.py`],
)

= Designs

== Local layout and data

The *schema* records which inputs each term uses, the encoding of each factor and the order and widths of the output columns. An input has a numbered slot. For example, the terms `region` and `region:hours` can refer to the same slot for region codes and still use different contrasts. The *binding* supplies the observations for each slot. Taking a sample can keep the schema while binding new arrays in the selected row order.

A *partition* records membership in groups. It can supply both a factor in a design and the groups for a calculation. Within a call the core can recognize the same code buffer with the same row count, code range and rules for excluded rows. Equal names or counts alone cannot establish this. A reference level that contributes zeros to the indicator columns is still a valid group.

*Direct blocks.* `design_blocks()` and `XtX.from_blocks()` accept numeric columns, codes or a local grouping, and an optional table of contrasts. Numeric columns vary fastest within each level. Supply just names and codes to get indicators. Raw codes and column positions start at one in R and zero in Python. Adding columns with `cbind()` or `XtX.column_stack()` can retain the codes. See the #link("r.html#columns-from-groups")[R] and #link("python.html#columns-from-groups")[Python] examples. For new observations supply fresh blocks with the same coding.

*Storage.* A schema can survive a change of data. Checks of finiteness and range belong to individual buffers. XtX can reuse a check on a private, immutable buffer even when a neighbouring column is borrowed. Borrowed values need checking on use. In R only the native slot holding the exact matrix can supply its cached dense snapshot. A design restored from disk needs fresh checks.

*Binding.* A local binding shares immutable storage and copies borrowed values it needs to retain. A design used only for shape and row alignment needs no copy of its entries. Use `design_own()` to share a snapshot across bindings.

== Formulas

*Preparation.* `model.matrix()` and `model.frame()` do a good deal of work in R before they reach C: non-standard evaluation, character columns turned into factors, contrasts, `xlev`, `na.action`. The package does not copy this code. The first design runs the installed `stats:::model.matrix.default()`, whatever its text, in an environment where its call to C returns what the C routine would have received (`r/R/prep.R`). A check on a small example confirms this. If it fails, a warning says so, and a design made from a formula is a dense matrix. `model.frame.default()` is patched at its first use, to avoid copies of the data (`r/R/frame.R`). If the installed code is not the code the patch was written for, the function of stats is used instead.

*Setup and fill.* R's C routine `modelmatrix()` is ported and split in two (`r/src/modelmatrix.c`). `xtx_setup()` performs every check, evaluates the contrasts, emits the warnings and computes the column names, in the order of R. `xtx_fill()` allocates the matrix, and `xtx_core_fill()`, which Python uses too, fills it in R's order of multiplication. The native reader resolves the slots against the current variables (`r/src/structured.c`). The reusable schema stores no pointers into those variables.

For local data, `as.matrix(D)` matches the finite entries of `model.matrix()` exactly, including the sign of zero. It preserves the sign of infinity and distinguishes `NA` from `NaN`. Column names, column order and attribute values agree. Attribute order and NaN payloads can differ.

*Plans.* A plan keeps what a design fixes for later data: the terms, the transformations that depend on the data (`poly()`, `ns()`, `scale()`) with their training parameters, the factor levels and the contrasts (`r/R/plan.R`). `design_matrix(plan, data)` applies it to new rows. Remote designs carry a plan too. A generic, #link("reference/r/design_parts.html")[`design_parts()`], extracts these parts from a fitted model (`r/R/parts.R`). Only a model whose own class, the first element of `class(fit)`, has a method is accepted. Another package can add methods.

*Python.* formulaic builds a model matrix in three steps: it evaluates each factor of the formula, decides which categorical factors lose a level so that the matrix is structurally full rank, and multiplies the encoded factors of each term column by column. The Python package is a formulaic materializer: formulaic's own code runs the first two steps, and XtX replaces the third (`python/src/XtX/_formulaic.py`). A numeric factor gives its encoded columns. A categorical factor gives integer codes and a small table: the encoded row of each level, given by formulaic's own contrast object, so that its entries are those formulaic puts in the matrix, whatever the contrasts. The dense fill multiplies the factors of each term in the order formulaic does (the factors with several columns, then the product of those with one column). For local data, `np.asarray(D)` matches finite entries exactly, including signed zeros. Interactions of narrow integers or `float32` variables can differ because XtX multiplies in float64 where formulaic can wrap around or round in the original type. A term that formulaic scales by a constant, `hashed()`, and a factor with an encoder of its own are not described in this way; such a design wraps formulaic's dense matrix.

= Products

Take term $t$ of the design. On row $i$, let $F_t (i)$ be the combined level of its factors, $N_t (i)$ the product of its numeric variables, and $C_t$ the Kronecker product of the contrast matrices of its factors, with one row per combined level. The columns of the term are

$ X_t [i, dot] = N_t (i) thin C_t [F_t (i), dot]. $

We can sum the numeric products within each pair of levels and then apply the contrasts. For two terms $s$ and $t$,

$ (X' W X)_(s t) = C_s ' M_(s t) C_t, quad M_(s t) [a, b] = sum_(i : F_s (i) = a, thin F_t (i) = b) w_i N_s (i) N_t (i). $

$M_(s t)$ is a weighted crosstab. For example, a treatment-coded factor and its interaction with a numeric variable use the same level on each row. With finite inputs, only matching levels can contribute to their product. XtX can store one sum per level.

#site-diagram("crossprod")

== How local products run

An ordinary product such as `crossprod(X, X * w)` in R or `X.T @ (w[:, None] * X)` in Python uses a small program with one result. The C compiler in `plan.c` defines these primitives for both languages. A prepared function can ask for several results in the same program.

Each result identifies a row expression and up to two designs. For a row expression $u$, the three reductions are $sum_i u_i$, $X' u$ and $X' "diag"(u) Z$. A projection $X b$ can feed another expression or return one value per row. A grouping assigns contributions to separate results.

For each requested product, `reduce.c` chooses how to read the operands and accumulate the answer.

- Dense matrices can use blocked BLAS products. A dense score $X' u$ can read contiguous columns.
- For indicator terms the core can skip structural zeros and accumulate only the relevant level pairs. A compiled function can reuse the positions of these sums in scratch space. Each call computes fresh sums.
- General rows supply individual entries. When the worker accumulators would exceed the scratch budget, the core can process the output in sections.

*Shared membership.* When a grouping and a factor use the same partition, the factor level is fixed within each group. For example, a score for `region:hours` grouped by `region` needs just one sum of hours times the response per group. The reducer places that sum in the columns specified by the encoding. The output keeps its full shape.

*Signed contrasts.* For finite inputs and a contrast table containing only $-1$, $0$ and $1$, the reducer can accumulate by level and combine the sums with the indicated signs. It combines the rounding corrections too, without first rounding each level sum to a double. A doubtful entry is recomputed exactly from the original rows. Other contrast values require multiplication on each row, where the product rounds before reduction.

*Selection and scaling.* A column selection narrows the operand and preserves order and repetitions in transpose products, cross-products and Gram diagonals. A Gram diagonal needs only the matching pairs. For a weighted Gram matrix the reducer computes one triangle and mirrors it after checking the entries.

The order of multiplications matters. Let $D$ be $X$ scaled by $s$. In `crossprod(D, D * w)`, the outer $w$ supplies the weight on two already scaled entries. Earlier scales apply in order. For example, multiplying $2^600$ by $2^(-600)$ twice gives $2^(-600)$. Combining the scales first would give zero. For a difference of designs the row reader applies each side's scales before subtraction and any outer scale afterwards.

*Rounding.* For finite local sums of products, the reducer checks each answer against a bound on its rounding error. A doubtful BLAS result can trigger a compensated sum and, if needed, exact accumulation of that cell. The check starts at the supplied entries and weights. It cannot recover digits lost in a transformation. Ordinary calls can propagate exceptional values. Prepared calls require finite active inputs, intermediates and results. Rowwise quadratic forms, QR, callbacks and database aggregates have their own arithmetic.

*Repeatability.* With the same inputs, build, hardware, BLAS and thread settings, a local reduction repeats exactly. Selecting a subset of prepared outputs leaves each requested result unchanged. The accuracy checks still apply across local execution methods and thread counts, but the last bits can differ.

== Compression

Some predictions and quadratic forms in R can reuse the answer for identical design rows (`xtx.dedup`). Two identical rows can have different weights or responses. For scores and Gram products the reducer keeps each contribution with its row. On DuckDB, `design_cells()` explicitly groups by predictor values and optionally one more key. It returns a local dense design of the cells, their counts and the requested totals. This is useful when many observations share predictors and the cells fit in memory.

*Threads.* Set `options(xtx.threads = 4)` in R or `XtX.options(threads=4)` in Python to use up to four XtX threads.

See #link("operations.html#products-and-sums")[R vs. Python] for the calls and #link("explorer/index.html")[Performance] for benchmarks.

== Prepared functions

A #link("fused-operations.html")[prepared function] describes the calculations for each row and the sums or products to return. `design_compile()` translates an ordinary function once. Bind it to local data or a DuckDB design. `design_prepare()` combines these two steps. `design_explain()` inspects a bound function for the requested outputs without executing it.

The compiler shares repeated arithmetic. If two outputs use the same designs in the same order and the same weight instruction, it computes the product once. Distinct reductions can also share a pass over the rows. For example, a logistic regression can use the same predictor for the loss, gradient and Hessian. A caller requesting only the loss skips work needed solely by the derivatives.

With `by`, XtX reduces each group separately. An optional `then` function computes cross-products of those grouped sums or scores. For example, a clustered covariance calculation can return just the sum of the outer products of the cluster scores.

Streaming callbacks have their own arithmetic. `design_reduce()` calls user code on batches of rows. The native `xtx_tile_evaluator()` in `xtx_tiles.h` supplies predictors, optional quadratic forms and derivative buffers. Its callback returns a sum per tile, must be safe on worker threads and must avoid the R API.

= Shared C core

The C core (`c/include/xtx_core.h` and `c/src/`) has no dependency on R or Python headers. Each binding supplies the design terms, scratch memory, error handling and access to BLAS and LAPACK.

#table(
  columns: (auto, 1fr),
  [*File*], [*Holds*],
  [`plan.c`], [Row instructions and the mapping from named outputs to distinct reductions],
  [`reduce.c`], [Shared execution of full, selected and grouped products, scores and Gram diagonals],
  [`xtx_arithmetic.h`, `exact.c`], [Rounding checks, compensated sums and exact accumulation of finite products],
  [`tiles.c`], [Dense weighted products and tile callbacks for native callers],
  [`structured.c`], [Term layouts, numeric products within factor levels and the dense fill],
  [`contract.c`], [Applying contrasts to sums over levels],
  [`rows.c`], [Reading row entries and selected columns, prediction and quadratic forms],
  [`keys.c`], [The groups of a key: how each variable is coded, the order of the levels, and new data among known levels],
  [`groups.c`], [Group codes, descriptive statistics, crosstabs, lookups, nesting and the groups of identical rows],
  [`chol.c`], [Pivoted Cholesky with the limited pivoting of `lm()`, column norms, centering transformations, QR rank checks, the factor of badly conditioned columns, and coefficient refinement],
  [`cells.c`], [Weighted moments of the observed combinations of factor levels: the state of `gram_operator()`],
  [`sql.c`], [The SQL generator of remote designs, in the SQL of DuckDB: from a description of the terms, the base and scan statements, one `GROUP BY` of all the factors or `GROUPING SETS` under a cap on the cells, identifier quoting and the keys of the results],
  [`sqltext.c`], [SQL for remote columns and statistics (`xtx_sql_text()`) and DuckDB queries for shared row programs (`xtx_rows_sql`)],
  [`dialect.c`], [The statements in the SQL of other databases],
  [`assemble.c`], [The products of a remote design from the sums a scan returns: $X' W X$, $X' y$ and column sums, per pair of terms through the contraction of `contract.c` when the table of cells is small, else cell by cell; the rules for missing values],
)

#table(
  columns: (auto, 1fr, auto),
  [*Host*], [*Hooks*], [*Source*],
  [R], [`R_alloc()`, `Rf_error()`, R's BLAS. The terms come from R's set-up list.], [`r/src/host.c`, `r/src/structured.c`],
  [Python], [A per-thread arena, `longjmp()` to the wrapper (which raises), SciPy's BLAS. The terms come from the bound schema.], [`python/src/XtX/_core.c`, `python/src/XtX/_formulaic.py`],
)

The core divides rows among workers. Where supported, XtX asks BLAS to use one thread per worker. Results can differ in the last digits across BLAS libraries and thread counts. QR has its own checks for rank and convergence.

Each package must build from its own directory, so `r/src/core/` and `python/src/XtX/core/` are copies of `c/`, made by `make sync` at the root of the repository and committed. `make sync-check` fails when a copy differs from `c/`, and the pre-commit hook (`make hooks`) refuses a commit that stages them out of step. Edit the files in `c/` only. See `CONTRIBUTING.md`.

= Out-of-core data

A remote design is made from the table or view of a database, or from Parquet files, which DuckDB reads. The rows stay there. Statements are written for DuckDB, and `c/src/dialect.c` translates them just before they are sent to another database. How to use it is in #link("out-of-core.html")[Out-of-core data].

== Ordinary and prepared queries

Ordinary calls use the SQL operations available for the source. A filter limits the rows before aggregation. Separate calls that request results send separate queries. A remote grouping can keep intermediate results in the database with `lazy = TRUE` in R or `lazy=True` in Python.

A prepared function on DuckDB uses the same row instructions and requested outputs as its local counterpart. All designs must refer to compatible rows of the same source. The SQL generator in `sqltext.c` emits a query for the active calculations, including any grouped second stage. DuckDB chooses how many times to scan the rows and how to sum the products. The local error checks do not apply to SQL aggregates.

See #link("operations.html")[R vs. Python] for the supported calls.

== Columns

The remote column is lazy. Arithmetic on it builds SQL, and nothing runs until values or a sum are asked for. `D %*% b` returns a column on a remote design and a vector in memory, so the same expression works on both.

An operation that reads rows takes all its columns at once and sends one statement. For example, `sum()` of several columns is one query. Columns combine when they come from the same design. The functions on columns are in `r/R/with.R`, `r/R/column.R` and `r/R/columns_public.R`. `with(D, expr)` evaluates the expression with the columns of the data bound to remote columns and `ifelse()`, `pmin()`, `pmax()` and the distribution functions bound to their SQL versions; an expression without a translation is evaluated in R into a temporary table.

== Groupings

A grouping assigns an integer code to each row (`r/R/groups_public.R`, `python/src/XtX/_groups.py`). In memory, `crossprod(g, x)` and `g.T @ x` treat the grouping as an indicator matrix. For vectors, matrices and designs, `design_statistic()` uses the same checked reduction for grouped sums and means as these indicator products. For example, the group $2^60$, $1$, $-2^60$ has sum $1$ and mean $1/3$. Adding in row order in double precision loses the unit.

Variance and standard deviation use a separate calculation. Two groupings give a sparse crosstab with its own arithmetic. Remote sums use SQL `GROUP BY`. In DuckDB, `g %*% values` joins values to the rows through a temporary table.

#table(
  columns: (auto, 1fr),
  [*Function*], [*Result*],
  [`design_groups(D, key)`], [The codes, the number of groups and the levels],
  [`design_statistic(x, "sum", by = g)`], [Descriptive sums of each column within groups],
  [`crossprod(g, x)`], [Indicator product with one row per group],
  [`crossprod(g1, w * g2)`], [A sparse matrix of weighted counts for each pair of groups],
  [`g %*% values`], [The column `values[codes]`],
)

See #link("operations.html#groups")[Groups].

== Ordinary SQL products

For $X' W X$, the core requests sums of numeric products by factor level. A single `GROUP BY` over all factors can supply several term pairs. The core considers the number of possible cells, the number of sums per cell and the limits of the database. If a joint table would be too large, it can request smaller tables through `GROUPING SETS` or separate statements (`c/src/sql.c`).

The core applies the contrasts to the returned sums in memory (`c/src/assemble.c`). A small table can use the contraction in `contract.c`. Otherwise the core processes the returned cells individually, avoiding a table of all possible level pairs. A key unique to each observation can still produce one result per input row.

The scan also counts the rows with a value too large or too small for a plain product of doubles. When there are any, the statement runs again with slower products that keep these values.

A variable that SQL cannot compute, such as a call to an R function with no translation, is evaluated in R once, on whole columns, into a temporary table. It is then a column like any other. Only the R package does this, and only with DuckDB.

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

`qr()` of a design decomposes $X P = Q R$ usually without forming the dense $X$ or the $n times p$ matrix $Q$ (`r/R/qr.R`; in Python `XtX.qr()`, `python/src/XtX/_qr.py`). The core takes all decisions for both packages (`xtx_qr_factor()` and `xtx_qr_solve()` in `c/src/chol.c`). It asks the package for the products that it needs, such as $X'X$ or $X' (X W)$ for a matrix $W$, which R or Python computes in memory or in the database.

- The first factor comes from a pivoted Cholesky decomposition of $X'X$. This squares the condition number. When the estimated squared condition number of the normalized columns exceeds $10^8$, the core can correct the factor from the rows. For example, with $Z = X R^(-1)$, factoring $Z' Z = C' C$ gives the improved factor $C R$. Work can concentrate on the troublesome columns.
- The pivot rule follows `lm()`. Near the rank tolerance the core checks residual norms against the data because $X'X$ alone may have lost the digits needed to decide.
- The core can refine the coefficients using the residuals $y - X b$. For a remote design it can compute $X' y - X' X b$ from existing sums. When the estimated squared condition number exceeds $10^6$, refinement reads the rows again.

*When centering is safe.* A sample can suggest a useful shift. For a structured design the core must also establish that the shifted design equals $X T$ for a change of basis $T$. Replacing hours by hours minus a constant in a regional slope requires earlier columns that can express the corresponding regional offset. For example, in `~ x + x:z`, shifting `x` in the interaction would require a separate `z` column. The check uses the term encodings, including levels absent from the sample. If the core cannot establish the identity or represent the coefficients safely, it declines the shift. For a remote design, up to 2,000 sampled rows supply candidate shifts. A missing term can require extra queries to correct the factor on the original columns. Centering a plain numeric matrix requires a first column of ones.

The usual factorization needs a few passes over the rows and storage of order $p^2$. Difficult cases can require more passes or a dense fallback. The factorization has separate rank and convergence checks. The accuracy of a single Gram entry says little about the conditioning of the fit.

The shared fixtures in `r/inst/golden` supply the same cases to R and Python. The differential tests in each language compare results with independent dense calculations.

= Costs

- A full product of designs with $p$ and $q$ columns returns $p q$ values per group. A selected block returns just the requested pairs. `gram_diagonal()` needs one sum per column.
- Rounding checks can require another pass over the rows for uncertain cells.
- Forming $X' X$ squares the condition number of a full-rank design. For nearly collinear columns, use `qr()` for its extra checks or center the variables.
- Data out of core must be in a #link("out-of-core.html#other-databases")[supported database] or Parquet files.
