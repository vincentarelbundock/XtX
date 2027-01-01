#import "/.calepin/calepin.typ" as calepin
#import "/site_diagrams.typ": site-diagram
#show: calepin.document

#set document(title: [Architecture])
#metadata((title: "Architecture")) <website-metadata>

#calepin.setup(echo: true, eval: false)

#title()

A model matrix repeats itself. Take 100,000 students in 100 schools: one column per school makes 10 million entries, 80 MB, and 99% of them are zeros. The same information fits in one integer per student, 0.4 MB. `XtX` keeps the integers and computes with them. To total test scores by school, it updates one total per student and avoids 10 million multiplications.

This page explains how that idea becomes a library: what a design is, how a product runs, why a few operations cover so many estimators, and when it pays.

= Overview

#site-diagram("overview")

The middle of the diagram is the heart of XtX. Your code is split into a few primitive operations, and the plan looks for work that can be avoided.

An ordinary product, such as `crossprod(D)` or `D.T @ y`, is a plan with a single result. To plan several results together, as in the diagram, give XtX the whole function with `design_prepare()`. Prepared functions run in memory or on DuckDB. Ordinary products also run on the other databases.

= Designs

A design has two parts:

- The *schema* says how to make the columns: the terms, the levels of each factor, the contrasts, and the order of the columns.
- The *data* are the codes and the numeric variables. A variable used in several terms is stored once: `x * g` needs `x` and the codes of `g`, and nothing for `x:g`.

Keeping them apart lets one schema serve many data sets. New rows are coded with the levels, polynomials and splines of the training data, which is what predictions need.

R's `model.matrix()` and Python's Formulaic decide the columns. XtX changes how they are stored. The dense entries match exactly, including the sign of zero, subject to Python's #link("python.html#differences-from-formulaic")[rules for numeric types and levels]. R `NA` and `NaN` stay distinct. The payload bits of a NaN and the storage order of R attributes can differ.

You can also build a design without a formula, from codes and numeric columns: see #link("r.html#columns-from-groups")[R] and #link("python.html#columns-from-groups")[Python].

= Products

In term $t$ of a design, row $i$ has a factor level $F_t (i)$ and a number $N_t (i)$, the product of its numeric variables. The contrast matrix $C_t$ has one row per level. The columns of the term are

$ X_t [i, dot] = N_t (i) thin C_t [F_t (i), dot]. $

The contrasts are the same for all rows of a level, so they can wait until the end. For two terms $s$ and $t$,

$ (X^top W X)_(s t) = C_s^top M_(s t) C_t, quad M_(s t) [a, b] = sum_(i : F_s (i) = a, thin F_t (i) = b) w_i N_s (i) N_t (i). $

$M_(s t)$ is a weighted crosstab. The pass over the rows only fills this small table. Applying the contrasts costs the same for a thousand rows or a billion.

In memory, the core picks a method for each product:

- *Numeric columns* go to BLAS, the library of fast matrix products, in blocks.
- *Factors* are summed by level, as above. Implicit zeros can be skipped when doing so preserves missing values and infinities.
- *Anything else* is computed row by row, from the entries that can be non-zero.

The checked reductions estimate rounding error for each result and recompute doubtful cells with more precision. A grouped sum and a product with the group indicator both recover `1` from `2^60, 1, -2^60`.

With fixed inputs and execution settings, local reductions repeat. Asking for another output of the same prepared function preserves the first. Different thread counts and representations can change the last digits. Symmetric products remain exactly symmetric.

= Primitives

Most estimators are combinations of six operations. Here $u$ is any number computed for each row:

#table(
  columns: (auto, auto, 1fr),
  [*Primitive*], [*Formula*], [*Examples*],
  [Predict], [$X b$], [Fitted values, linear predictor],
  [Row arithmetic], [$u = g(X b, y, w)$], [Residuals, probabilities, weights],
  [Quadratic form], [$"diag"(X V X^top)$], [Variances of predictions, leverage],
  [Sum], [$sum_i u_i$], [Log-likelihood, residual sum of squares],
  [Score], [$X^top u$], [$X^top y$, gradient],
  [Cross-product], [$X^top "diag"(u) Z$], [$X^top X$, Hessian, robust variance, instruments],
)

The first three give one value per row, which can feed the next operation: predictions become residuals, then weights. The last three add up the rows, and can do so *by group*. That gives clustered errors, one regression per group, or a fast bootstrap.

So a Newton step for a logistic regression is one $X b$, one $X^top u$ and one $X^top "diag"(u) X$. Loops, solvers and decisions stay in your R or Python code. The #link("recipes.html")[recipes] are mostly built this way.

Since these are ordinary matrix operations, the same function can often run on a dense matrix, a design or a database table. When a solver calls it many times, `design_prepare()` reads the function once and plans it as a whole:

- An expression used by several results is computed once.
- Several results can share one pass over the rows.
- Results you do not ask for are skipped, for example the Hessian when a line search needs only the loss.

See #link("fused-operations.html")[Fused operations].

= Why it is fast

- *Skip the zeros.* For each row, the work depends on the number of terms, not on the number of dummy columns.
- *Never build the matrix.* This saves the time to fill it and the memory to hold it.
- *Compute each sum once.* In `y ~ x * f`, several blocks of $X^top X$ need the same sums. $X^top W X$ is symmetric, so half is enough.
- *Return only what is asked.* #link("recipes.html#intervals")[`quadratic_diagonal()`] gives the $n$ variances of the predictions without the $n times n$ matrix, and `gram_diagonal()` the diagonal of $X^top W X$ alone. See #link("saving-work.html")[Computing less].
- *Stay in the cache.* Rows are processed in small blocks, on several threads when there is enough work.
- *Remember.* Checks of the data, groupings and plans are reused from one call to the next when the data cannot have changed.

= When it pays

On the #link("explorer/index.html")[Performance] page, with 100,000 rows, 128 columns and the time to build the matrix included, the median operation on a design with factors is about 20 to 30 times faster than base R or NumPy. The gain grows with the rows and the columns.

#table(
  columns: (1fr, 1fr),
  [*Large gains*], [*Small gains, or none*],
  [Factors with many levels, and their interactions], [Only numeric variables: there are no zeros to skip],
  [Many rows], [A few thousand rows and a few columns: the setup can take longer than the calculation],
  [A matrix built for a few operations], [A dense numeric matrix already in memory: base R and NumPy call BLAS directly],
  [Data larger than memory, or already in a database], [Thousands of coefficients: solving the equations takes over, whatever the speed of $X^top X$],
)

For a factor with thousands of levels, keep $X^top X$ #link("recipes.html#wide-factors")[sparse] or #link("recipes.html#fixed-effects")[subtract the group means].

= Least squares

`qr()` factors $X^top X$, which is $p times p$, instead of the $n times p$ matrix. This is fast, but it squares the condition number, so nearly collinear columns lose digits. XtX estimates the problem and adds work only when needed: it corrects the factor with another pass over the rows, and refines the coefficients from the residuals. Redundant columns are found with the rule of `lm()`. Solving with `crossprod(D)` yourself skips these checks.

= Databases

The weighted crosstab $M_(s t)$ is a `GROUP BY`. So for $X^top W X$, the database returns sums by level, and the core applies the contrasts in memory. The number of rows sent back depends on the levels, not on the size of the table.

- *Columns are lazy.* `y - D %*% b` in R, or `y - D @ b` in Python, is a SQL expression. Nothing runs until a sum or the values are needed.
- *One call, one answer.* Separate products send separate queries. On DuckDB, a prepared function sends one query for all its results.
- *One dialect.* XtX writes SQL for DuckDB, and translates it for #link("out-of-core.html#other-databases")[other databases].

The database adds the numbers, so the rounding checks of the C core do not apply there. See #link("out-of-core.html")[Out-of-core data].

= Source

The #link("https://github.com/vincentarelbundock/XtX")[repository] has three parts. `c/` holds the numerical methods, the choice between them and the SQL. `r/` and `python/` read formulas, hold the data and call the core, so both languages give the same answers.

#table(
  columns: (auto, 1fr, 1fr, 1fr),
  [*Task*], [*C core* (`c/src/`)], [*R* (`r/R/`)], [*Python* (`python/src/XtX/`)],
  [Build a design], [`structured.c`], [`design_matrix.R`, `blocks.R`], [`_formulaic.py`, `_blocks.py`],
  [Plan a function], [`plan.c`], [`prepared_function.R`, `prepared.R`], [`_prepared.py`, `_plan.py`],
  [Run products], [`reduce.c`, `tiles.c`, `rows.c`, `contract.c`], [`algebra.R`, `row_program.R`], [`_algebra.py`, `_design.py`],
  [Check rounding], [`exact.c`, `xtx_arithmetic.h`], [], [],
  [Group rows], [`keys.c`, `groups.c`, `reduce.c`], [`groups_public.R`], [`_groups.py`],
  [Least squares], [`chol.c`], [`qr.R`], [`_qr.py`],
  [Databases], [`sql.c`, `sqltext.c`, `dialect.c`, `assemble.c`], [`remote_sql.R`, `row_sql.R`], [`_remote.py`, `_row_sql.py`],
)

`CONTRIBUTING.md` explains how to build, test and change the code. The #link("https://github.com/vincentarelbundock/XtX/tree/main/notes")[notes] record the design decisions and the experiments that failed.
