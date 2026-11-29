#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Architecture])
#metadata((title: "Architecture")) <website-metadata>

#calepin.setup(echo: true, eval: false)

#title()

This page describes how `xtx` is built, for readers who want to know where a result comes from or where to look in the source. File names refer to the #link("https://github.com/vincentarelbundock/xtx")[repository].

= Overview

A model matrix is highly redundant. A factor with 1,000 levels fills 999 columns, but each row holds one integer code. The package keeps that compact description (factor codes, numeric variables, contrast matrices and the layout of the columns) and computes with it.

Three choices follow:

+ *A design is a description of the matrix.* The dense matrix is built only by `as.matrix()`, and then it is identical to the result of `model.matrix()`.
+ *Products are sums over rows.* $X'X$, $X'y$, column sums and grouped sums are computed from codes and numbers, without the dense matrix.
+ *Each operation has two methods.* One runs in C on data in memory. The other writes SQL for data in DuckDB tables or Parquet files. Code written with these operations runs on both.

= Layers

#table(
  columns: (auto, 1fr, auto),
  [*Layer*], [*Role*], [*Source*],
  [Frame and plan], [R's own model frame, and what new data must reuse: transformations, levels, contrasts], [`R/frame.R`, `R/prep.R`, `R/plan.R`, `R/parts.R`],
  [Design], [Checks, contrasts and column names as in R. The dense fill.], [`R/design_matrix.R`, `src/modelmatrix.c`],
  [Kernels], [Products with a design in memory, from codes and numbers], [`R/algebra.R`, `R/structured.R`, `src/structured.c`, `src/kernels.c`, `src/groups.c`],
  [Primitives], [The operations on designs and columns, with a method in memory and a remote method], [`R/primitives.R`, `R/primitives_lookup.R`, `R/primitives_fused.R`],
  [Columns and groupings], [The public column type and the grouping functions], [`R/column.R`, `R/columns_public.R`, `R/groups_public.R`, `R/group_codes.R`, `src/fe.c`],
  [Remote], [Designs over DuckDB tables, queries and Parquet files. The SQL engine.], [`R/remote.R`, `R/remote_sql.R`, `R/remote_compress.R`, `R/remote_resolve.R`],
  [Least squares], [`qr()` of a design, and exact centering], [`R/qr.R`, `R/center.R`],
)

= Designs

*Preparation.* `model.matrix()` and `model.frame()` do a good deal of work in R before they reach C: non-standard evaluation, character columns turned into factors, contrasts, `xlev`, `na.action`. The package does not copy this code. At load time it takes the installed `stats:::model.matrix.default()` and makes it return what its call to C would have received (`R/prep.R`). `model.frame.default()` is patched in the same way (`R/frame.R`). If the installed code is not the code a patch was written for, the function of stats is used instead.

*Setup and fill.* R's C routine `modelmatrix()` is ported and split in two (`src/modelmatrix.c`). `xtx_setup()` performs every check, evaluates the contrasts, emits the warnings and computes the column names, in the order of R. `xtx_fill()` allocates the matrix and fills it. A design is the result of the setup plus the variables.

The fill performs the same floating point operations as R, cell by cell. Only the order in which rows are visited changes. This is why `as.matrix(D)` is identical to `model.matrix()`, including `NA`, `NaN`, `Inf` and the sign of zero.

*Plans.* A plan keeps what a design fixes for later data: the terms, the transformations that depend on the data (`poly()`, `ns()`, `scale()`) with their training parameters, the factor levels and the contrasts (`R/plan.R`). `design_matrix(plan, newdata)` applies it to new rows. Remote designs carry a plan too. `design_parts()` is a generic that extracts these parts from a fitted model (`R/parts.R`); see the #link("recipes/package-developers.html")[recipes for package developers].

= Products

Take term $t$ of the design. On row $i$, let $F_t (i)$ be the combined level of its factors, $N_t (i)$ the product of its numeric variables, and $C_t$ the Kronecker product of the contrast matrices of its factors, with one row per combined level. The columns of the term are

$ X_t [i, dot] = N_t (i) thin C_t [F_t (i), dot]. $

A product with the design then separates in two parts: a sum over rows, which involves only codes and numbers, and a small dense product with the $C_t$. For two terms $s$ and $t$,

$ (X' W X)_(s t) = C_s ' M_(s t) C_t, quad M_(s t) [a, b] = sum_(i : F_s (i) = a, thin F_t (i) = b) w_i N_s (i) N_t (i). $

$M_(s t)$ is a weighted crosstab. In memory it is one pass over the rows in C. In a database it is a `GROUP BY` over the factors of the two terms. $X' W y$ and column sums have the same form with one term.

In memory there are two sets of kernels:

#table(
  columns: (auto, 1fr, auto),
  [*Kernels*], [*Used when*], [*Source*],
  [Structured], [Every input is finite and no product can overflow. They use the factorization above, and agree with the dense computation up to rounding.], [`src/structured.c`],
  [Row], [Every other case, and Jacobians that combine the rows of two designs. They list the columns of each row that can be non-zero, with values computed in the order of the dense fill, so that `0 * Inf` is `NaN` where the dense matrix has it.], [`src/kernels.c`],
)

*Repeated rows.* Rows with the same factor codes and the same numeric values give the same row of the design. When a design has far fewer such patterns than rows, the kernels compute once per pattern (`src/groups.c`, `R/algebra.R`, option `xtx.dedup`). `design_patterns()` returns the patterns with the sufficient statistics of a response (`R/exports.R`).

*Threads.* The dense fill and the kernels can run on several threads (`options(xtx.threads = )`). The default is half of the available threads.

The diagram follows $X' W X$ through these choices, in the order in which `crossprod()` makes them (`R/algebra.R`; `R/remote.R` for a remote design). $X' y$, $X B$ and grouped sums try the same kernels in the same order.

#calepin.chunk(
  echo: false,
  eval: true,
  results: "render",
  fig-width: "100%",
  fig-alt-text: "Flowchart of crossprod() of a design. In memory: the structured kernel when it applies and its result is finite; otherwise the row kernel when the design comes from a formula with at most 32 variables in a term, on the distinct rows when the option xtx.dedup finds few of them; otherwise dense algebra. For a remote design: one scan grouped by the factors and numeric variables when the product is compressed, otherwise one statement with GROUP BY GROUPING SETS over the factor cells of each pair of terms, with the contrasts applied in R.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 20, "rankSpacing": 26, "padding": 10}}}%%
flowchart TD
  op["crossprod(D), crossprod(D, w * D)"] --> rem{"remote<br/>design?"}
  rem -- no --> st{"structured kernels apply?<br/>(finite inputs, no overflow,<br/>at most 2^23 moments)"}
  st -- yes --> sk["Structured kernel: one pass sums<br/>w N_s N_t by factor cell; the<br/>contrasts are applied to the sums"]
  sk --> fin{"result<br/>finite?"}
  fin -- no --> rk
  st -- no --> rk{"row kernels apply?<br/>(design from a formula,<br/>at most 32 variables<br/>in a term)"}
  rk -- no --> dense["Dense algebra<br/>on as.matrix(D)"]
  rk -- yes --> dd{"xtx.dedup: TRUE, or 'auto'<br/>with 4 entries per row<br/>or more and at most half<br/>the rows distinct?"}
  dd -- yes --> pk["Row kernel on the<br/>distinct rows, weights<br/>summed within patterns"]
  dd -- no --> rr["Row kernel<br/>on every row"]
  rem -- yes --> cp{"compressed?<br/>(next diagram)"}
  cp -- yes --> cells["One scan: GROUP BY the factors<br/>and the numeric variables;<br/>the product in R, from the<br/>design of the cells"]
  cp -- no --> gs["One statement: GROUP BY<br/>GROUPING SETS over the<br/>factor cells of each pair of<br/>terms; contrasts applied in R"]
  fin -- yes --> out
  dense --> out
  pk --> out
  rr --> out
  cells --> out
  gs --> out
  out(["X'WX, a p × p matrix in R"])
```
]

The functions are listed in #link("operations.html#algebra")[Operations], and timed in #link("benchmarks.html")[Benchmarks].

= Remote data

A remote design is made from a DuckDB table, a SQL query or Parquet files. The rows stay in the database. See #link("out-of-core.html")[Out-of-core].

== Primitives

`R/primitives.R` defines a small set of operations on a *design* and on *columns*. A column holds one value per row of a design.

#table(
  columns: (auto, 1fr, 1fr),
  [], [*In memory*], [*Remote*],
  [Design], [Class `xtx_matrix`], [Class `xtx_remote`: a source, a plan, and how to compute each variable in SQL],
  [Column], [Numeric vector or matrix], [Class `xtx_column`, made by `design_column()`: SQL expressions over the rows of the design],
  [Method], [C kernels], [SQL sent to DuckDB],
)

The operations are:

- products with the design: $X'X$, $X'c$, $X B$ and $op("rowSums")((X V) circle.small X)$;
- sums and grouped sums of columns, and crosstabs of two groupings;
- lookups of one value per group, and subsets of rows;
- arithmetic on columns: `+`, `*`, comparisons, `exp()`, `log()` and other functions.

Missing values follow R: SQL `NULL` is `NA`, and a sum returns `NA` where `sum()` does.

== Columns

The remote column is lazy. Arithmetic on it builds SQL, and nothing runs until values or a sum are asked for. `D %*% b` returns a column on a remote design and a vector in memory, so the same expression works on both.

An operation that reads rows takes all its columns at once and sends one statement. For example, `sum()` of several columns is one query. Columns combine when they come from the same design.

`as.vector()`, `as.matrix()` and `as.data.frame()` read the values into R. `col_compute()` stores a column in a table of the database. Base generics such as `sum()`, `mean()`, `range()` and `round()` have methods for columns, and what base R cannot dispatch on is exported as `col_ifelse()`, `col_pmin()`, `col_pmax()` and `col_sums()` (`R/column.R`, `R/columns_public.R`). See #link("operations.html#columns")[Columns].

== Groupings

A grouping assigns an integer code to each row (`R/groups_public.R`). In memory the codes come from one pass in C. Remotely the distinct values of the key are read, sorted in R and written to a temporary table, and a join turns them into codes.

#table(
  columns: (auto, 1fr),
  [*Function*], [*Result*],
  [`design_groups(D, key)`], [The codes, the number of groups and the levels],
  [`group_sums(col, g)`], [Sums of columns within groups: one `GROUP BY` remotely, one pass in C in memory],
  [`group_crosstab(g1, g2, w)`], [A sparse matrix of weighted counts for each pair of groups],
  [`group_lookup(values, g)`], [The column `values[codes]`],
  [`group_nested(g1, g2)`], [Whether each group of `g1` lies within one group of `g2`],
)

See #link("operations.html#groupings")[Groupings].

== SQL engine

For a remote design, the sums of a term, or of a pair of terms for $X' W X$, are `GROUP BY` aggregates over the factor columns as stored (`R/remote_sql.R`). All of them come from one statement (`GROUP BY GROUPING SETS`). R then turns levels into codes and applies the contrasts $C_t$ to the sums that come back.

What comes back is bounded by the cells of the terms involved. It does not grow with the number of rows.

A variable that SQL cannot compute, such as a call to an R function with no translation, is evaluated in R once, batch by batch, into a column of a temporary table. It is then a column like any other.

== Compression

When the data have few patterns, the scan also groups by the numeric variables of the design. It returns each cell with its number of rows and the sums of the weights and responses, and the products are computed in memory from the cells (`R/remote_compress.R`).

With `options(xtx.remote_compress = "auto")`, the default, each operation has its own rule, because compression does not pay equally: column sums have no products to save, while a GLM reads the patterns at every iteration. Two estimates then decide whether to try, one from a sample and one from `approx_count_distinct()`, and the scan itself gives up when it finds too many cells.

#calepin.chunk(
  echo: false,
  eval: true,
  results: "render",
  fig-width: "75%",
  fig-alt-text: "Flowchart of the decision to compress an operation on a remote design. No compression when the option xtx.remote_compress is FALSE, when rows with missing values are kept, or with fewer than two rows. With TRUE the scan is always tried. With auto, the rule of the operation applies: never for column sums; for crossprod(), designs with at least 8 numeric columns and patterns at most 1% of the rows; 20% for glm_xtx(); 0.1% for lm_xtx(). A DOUBLE column with many distinct values in a sample rules compression out, then an estimate of the number of patterns must be within the rule and at most one million. The scan groups by the factors and numeric variables, and falls back to the ordinary scan when it finds more cells than its limit.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 20, "rankSpacing": 26, "padding": 10}}}%%
flowchart TD
  op["An operation on a remote design:<br/>crossprod(), colSums(), lm_xtx(), glm_xtx()"] --> off{"xtx.remote_compress = FALSE<br/>(or compress = FALSE), rows kept<br/>with na.pass, or fewer than 2 rows?"}
  off -- yes --> plain
  off -- no --> on{"xtx.remote_compress = TRUE<br/>(or compress = TRUE)?"}
  on -- "yes: limit, the<br/>number of rows" --> trial
  on -- "no: 'auto'" --> rule["Rule of the operation: colSums(), colMeans(): never.<br/>crossprod(): 8 numeric columns, 1% of the rows.<br/>glm_xtx(): 20%. lm_xtx(): 0.1%.<br/>Weighted lm_xtx(): 8 numeric columns, 0.1%."]
  rule --> num{"never, or fewer numeric<br/>columns than the rule asks?"}
  num -- yes --> plain
  num -- no --> dbl{"a DOUBLE column with more<br/>distinct values than half<br/>of a sample of rows?"}
  dbl -- yes --> plain
  dbl -- no --> est{"estimated patterns<br/>(approx_count_distinct) at most<br/>the rule's share of the rows,<br/>and at most 1e6?"}
  est -- no --> plain
  est -- "yes: limit, half the rows<br/>and at most 1e6" --> trial
  trial["Scan: GROUP BY the factors and the<br/>numeric variables of the design"] --> lim{"more cells than<br/>the limit, or as<br/>many as rows?"}
  lim -- "yes: no cell<br/>comes back" --> plain["Ordinary scan: GROUP BY<br/>the factor cells only"]
  lim -- no --> comp(["Compressed: computed in R<br/>from the cells"])
```
]

A numeric column is a distinct product of numeric variables in a term. The shares of the rows are provisional: `xtx.remote_compress_ratio` caps them, and `xtx.remote_compress_max` sets the limit of one million patterns. In memory the rule is that of repeated rows above (option `xtx.dedup`).

= Least squares

`qr()` of a design decomposes $X P = Q R$ without the dense $X$ or the $n times p$ matrix $Q$ (`R/qr.R`).

- $R$ is the Cholesky factor of $X'X$, from `crossprod()`.
- Columns are pivoted with the rule of `lm()`. Columns close to the tolerance are checked against the data, because $X'X$ alone is not accurate enough to judge them.
- Coefficients solve the normal equations. They are then refined from the residuals $y - X b$. Each step costs one $X b$ and one $X' r$.
- Numeric variables far from zero are centered when that is an exact linear transform of the design (`R/center.R`). This keeps $X'X$ accurate. Remote designs are centered whenever possible. Designs in memory are centered only when $X'X$ is badly conditioned.

The cost is a few passes over the rows, and memory of order $p^2$. The result works with `qr.coef()`, `qr.fitted()`, `qr.resid()` and `solve()`.

= Costs

- Only the dense matrix is exact. Products and `qr()` agree with the dense computation up to rounding, not bit for bit.
- Least squares goes through $X'X$. On badly conditioned designs the coefficients agree with a Householder QR to fewer digits. In memory, `qr()` falls back to the dense decomposition when $X'X$ cannot represent the scale of the columns.
- Memory is of order $p^2$ for $X'X$. A design with very many columns is not the intended use.
- Remote data must be in DuckDB, or in Parquet files that DuckDB reads.

The companion package `xtx.fit` fits models with the exported functions of `xtx` only: see #link("fit/lm_xtx.html")[`lm_xtx()`] and #link("fit/fixed_effects.html")[fixed effects].
