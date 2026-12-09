#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Out-of-core data])
#metadata((title: "Out-of-core data")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

#calepin.elements.callout(kind: "note", title: "Python")[
Out-of-core designs are mostly R. The Python package has the core of it: `design_matrix(formula, con, table = "d")` with a DuckDB connection gives a design whose `crossprod()`, `D.T @ y`, column sums and `design_statistic()` (also by group and with weights) are computed in the database, with the same SQL generator and assembly as R. `design_matrix(formula, "path/*.parquet")` also takes Parquet paths (a string with globs, or a list), as in R, and `design_moments()` works on a remote design. Python also has lazy columns (`D @ b`, `D.sum(axis=1)`, `quadratic_diagonal(D, V)`, arithmetic and `exp`, `log`, `sqrt`, `abs`, and `D.column(expr)`, R's `with(D, expr)`, translated to SQL; `np.asarray(col)` evaluates them). Compression works in Python too (`design_matrix(..., compress = "auto" | True | False)`, the same statements and rule as R). Python does not have the rest of this page: row selection, columns stored in tables, comparisons and `with_data()`. Everything below is R.
]

When the data do not fit in memory, they can stay in Parquet files or in a DuckDB table. Here `d` is a data frame and `"d.parquet"` a file with the same rows. The code does not change: only the data argument does. The rows stay in the database: products with the design run there, and only small results come back. This needs the DBI and duckdb packages, and only DuckDB connections are supported.

#calepin.setup(fenced-chunks: false)
#table(
  columns: (1fr, 1fr),
  [*In memory*], [*Out of core*],
  [```r
data <- d
```],
  [```r
data <- "d.parquet"
```],
  [```r
D <- design_matrix(y ~ x + g, data)
y <- with(D, y)
XtX <- crossprod(D)
solve(XtX, crossprod(D, y))
```],
  [```r
D <- design_matrix(y ~ x + g, data)
y <- with(D, y)
XtX <- crossprod(D)
solve(XtX, crossprod(D, y))
```],
)
#calepin.setup(fenced-chunks: true)

The same code, run on both, gives the same results:

```r
library(XtX)
set.seed(1)
d <- data.frame(x = rnorm(1000), g = sample(c("a", "b", "c"), 1000, TRUE))
d$y <- d$x + (d$g == "b") + rnorm(1000)
d$id <- seq_len(1000)
d$w <- runif(1000, 0.5, 2)

# the same rows, in a Parquet file
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
pq <- file.path(tempdir(), "d.parquet")
invisible(DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT PARQUET)", pq)))

run <- function(data) {
    D <- design_matrix(y ~ x + g, data)
    y <- with(D, y)
    XtX <- crossprod(D)
    list(crossprod = XtX, means = colMeans(D), coef = drop(solve(XtX, crossprod(D, y))))
}
all.equal(run(d), run(pq))
run(pq)$coef
```

A DuckDB table takes a connection and the name of the table (or a `sql` query) in place of the file:

```r
D <- design_matrix(y ~ x + g, con, table = "d")
all.equal(drop(solve(crossprod(D), crossprod(D, "y"))), run(d)$coef)
```

= Algebra in the database

The operations of the #link("operations.html")[Operations] page work as in memory. Where a vector would weight or group the rows, give a column name or a `DBI::SQL()` expression, and select rows with a SQL condition:

```r
crossprod(D, "w" * D)                   # X'WX, weighted by the column w
design_statistic(D, "sum", by = "g")    # sums by the values of g
D[DBI::SQL("x > 0"), ]                  # a remote design of the selected rows
```

SQL computes factors, character and logical columns, numeric columns, interactions, and `log()`, `exp()`, `sqrt()` and `abs()`. Any other term, such as `poly()` or `splines::ns()`, is evaluated in R once, batch by batch, into a temporary table, which the design then reads like the others. `summary()` shows which terms SQL computes:

```r
summary(design_matrix(y ~ splines::ns(x, 3) + g, con, table = "d"))
```

To fit in R and score in the database, pass a fitted model (or a design) in place of the formula: its levels, contrasts and transformations are used.

```r
fit <- lm(y ~ x + g, d)
design_matrix(fit, con, table = "d") %*% coef(fit)
```

= Columns

A result with one value per row, such as `D %*% beta`, is a column: a SQL expression over the rows, which nothing evaluates until a sum, a product or `as.vector()` asks for its values. `with(D, expr)` makes a column from any R expression over the data and other columns of the design. `as.data.frame()` reads values with columns of the data that identify the rows, since remote rows have no order, and `compute` stores a column in a table, so that later queries read it instead of computing it again:

```r
beta <- solve(crossprod(D), crossprod(D, "y"))
r <- with(D, y - D %*% beta)
r
head(as.data.frame(r, keep = "id", nm = "resid"))
r2 <- with(D, r^2, compute = TRUE)              # a temporary table
sum(r2)
rt <- with(D, r, compute = "resid", nm = "resid") # a permanent table
```

A column is valid while its connection is open: the views and temporary tables it reads belong to the session of the connection. To keep values, store them in a permanent table with `compute = "name"`, or read them into R.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]

The recipes show a whole estimator on a database: #link("recipes/standard_errors.html#on-a-database")[robust standard errors].

= Larger data

A Parquet file with 100 million rows, written by DuckDB itself, so that R never holds the data. It is a panel: 10 million individuals, each observed 10 times, once a year. The file is written in a separate R process, so that its memory does not count in the measurements below.

```r
pq <- file.path(tempdir(), "big.parquet")
callr::r(function(pq) {
    con <- DBI::dbConnect(duckdb::duckdb())
    DBI::dbExecute(con, paste0("
      COPY (
        SELECT *, 1 + x1 + 2 * x2 - x3 + (id % 13) / 10 + year / 10 + random() - 0.5 AS y
        FROM (SELECT i // 10 AS id, i % 10 AS year, random() AS x1, random() AS x2, random() AS x3
              FROM range(100000000) t(i))
      ) TO '", pq, "' (FORMAT PARQUET)"))
    DBI::dbDisconnect(con)
}, list(pq))
```

`crossprod()` on the 100 million rows is one pass over the file, which keeps only a few sums, and so are the least squares coefficients from `X'X` and `X'y`. Sums by group run in DuckDB too, and only the result comes back:

```r
D <- design_matrix(y ~ x1 + x2 + x3, pq)
XtX <- crossprod(D)
drop(solve(XtX, crossprod(D, "y")))
design_statistic(D, "sum", by = "year")
```

The time each one takes on the 100 million rows, on the machine that built this page:

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 2.6,
  fig-alt-text: "Bar chart of the time taken by crossprod(), by the least squares coefficients and by sums by year, on a Parquet file with 100 million rows.",
)[
```r
source(file.path("benchmarks", "chart.R"))
elapsed <- function(expr) system.time(expr)[["elapsed"]]
bench_bars(data.frame(
    command = c("crossprod(D)", 'solve(crossprod(D), crossprod(D, "y"))', 'design_statistic(D, "sum", by = "year")'),
    ms = c(elapsed(crossprod(D)), elapsed(solve(crossprod(D), crossprod(D, "y"))),
           elapsed(design_statistic(D, "sum", by = "year"))),
    xtx = TRUE), time = "Time, seconds")
```
]

#calepin.chunk(echo: false, results: "hide")[
```r
# peak memory of a fresh R process (R and DuckDB) during X'X and X'y, from
# /proc on Linux: a computation run after another in the same process would
# reuse memory that the allocator kept
peak <- callr::r(function(pq) {
    suppressMessages(library(XtX))
    mb <- function(key) as.numeric(gsub("[^0-9]", "", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024
    start <- mb("VmRSS")
    D <- design_matrix(y ~ x1 + x2 + x3, pq)
    solve(crossprod(D), crossprod(D, "y"))
    mb("VmHWM") - start
}, list(pq))
```
]

#calepin.chunk(echo: false, results: "typst")[
```r
gb <- function(mb) if (mb >= 1024) sprintf("%.1f GB", mb / 1024) else sprintf("%s MB", format(round(mb), big.mark = ","))
cat(sprintf("Run on its own, the least squares computation raised the memory of the R process (R and DuckDB) by %s at its peak.\n", gb(peak)))
```
]

DuckDB may use up to 80% of the RAM by default. On a small or busy machine, cap it with `memory_limit` on a connection of your own, and pass the files as a query: `design_matrix(f, con, sql = "SELECT * FROM read_parquet('big.parquet')")`. DuckDB then spills to a folder in R's temporary directory when it needs to, which needs free disk space (`temp_directory` chooses another).

When the data fit comfortably in memory, a data frame is faster: an in-memory computation needs room for the data and a few times their size. Out-of-core data are for files larger than memory, or for when memory must stay bounded.

= Differences

- Results with one value per row, such as `D %*% beta`, are columns in the database, not vectors, until their values are read (see #link("#columns")[Columns]). They have no row order: rows are matched to the data through its columns.
- Compression (`options(xtx.remote_compress = )`) decides with rules of its own on a database (see #link("architecture.html#compression")[Compression]); the results are the same either way.
- `within()`, which gives a design new values of its variables, works only in memory: to score other values in the database, put them in a table and apply the design to it (`design_matrix(D, con, table = )`).
- Variables without a SQL translation are evaluated in R, in batches of `getOption("xtx.chunk_size", 250000)` rows. `as.matrix()` refuses to collect more than 100,000 rows unless `force = TRUE`.
- Missing values follow R: SQL `NULL` is `NA`, and a sum returns `NA` where `sum()` does.
- Remote designs keep only the algebra promise: results agree with the in-memory computation up to rounding. With infinite values in the data, `NaN` and `Inf` can land in other places than in the dense computation. See `?design_remote` for the details.

How the SQL is built, and when the rows are compressed, is in #link("architecture.html#out-of-core-data")[Architecture].
