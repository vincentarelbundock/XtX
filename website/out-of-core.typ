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
y <- design_column(D, "y")
XtX <- crossprod(D)
solve(XtX, crossprod(D, y))
```],
  [```r
D <- design_matrix(y ~ x + g, data)
y <- design_column(D, "y")
XtX <- crossprod(D)
solve(XtX, crossprod(D, y))
```],
)
#calepin.setup(fenced-chunks: true)

The same code, run on both, gives the same results:

```r
library(xtx)
set.seed(1)
d <- data.frame(x = rnorm(1000), g = sample(c("a", "b", "c"), 1000, TRUE))
d$y <- d$x + (d$g == "b") + rnorm(1000)

# the same rows, in a Parquet file
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
pq <- file.path(tempdir(), "d.parquet")
invisible(DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT PARQUET)", pq)))

run <- function(data) {
    D <- design_matrix(y ~ x + g, data)
    y <- design_column(D, "y")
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

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]

The recipes show more on a database: #link("recipes/algebra.html#duckdb-and-parquet")[designs, algebra and columns] and #link("recipes/standard_errors.html#on-a-database")[robust standard errors].

= Larger data

A Parquet file with 100 million rows, written by DuckDB itself, so that R never holds the data. It is a panel: 10 million individuals, each observed 10 times, once a year. The file is written in a separate R process, so that its memory does not count in the measurements below.

```r
library(tictoc)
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

`crossprod()` on the 100 million rows is one pass over the file, which keeps only a few sums, and so are the least squares coefficients from `X'X` and `X'y`:

```r
D <- design_matrix(y ~ x1 + x2 + x3, pq)
tic("crossprod()")
XtX <- crossprod(D)
toc()

tic("least squares")
drop(solve(XtX, crossprod(D, "y")))
toc()
```

Sums by group run in DuckDB too, and only the result comes back:

```r
tic("design_statistic() by year")
design_statistic(D, "sum", by = "year")
toc()
```

#calepin.chunk(echo: false, results: "hide")[
```r
# peak memory of a fresh R process (R and DuckDB) during X'X and X'y, from
# /proc on Linux: a computation run after another in the same process would
# reuse memory that the allocator kept
peak <- callr::r(function(pq) {
    suppressMessages(library(xtx))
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

- Results with one value per row, such as `D %*% beta`, are columns in the database, not vectors, until their values are read (see #link("recipes/algebra.html#database-columns")[database columns]). They have no row order: rows are matched to the data through its columns.
- Compression (`options(xtx.remote_compress = )`) decides with rules of its own on a database (see #link("architecture.html#compression")[Compression]); the results are the same either way.
- Variables without a SQL translation are evaluated in R, in batches of `getOption("xtx.chunk_size", 250000)` rows. `as.matrix()` refuses to collect more than 100,000 rows unless `force = TRUE`.
- Missing values follow R: SQL `NULL` is `NA`, and a sum returns `NA` where `sum()` does.
- Remote designs keep only the algebra promise: results agree with the in-memory computation up to rounding. With infinite values in the data, `NaN` and `Inf` can land in other places than in the dense computation. See `?design_remote` for the details.

How the SQL is built, and when the rows are compressed, is in #link("architecture.html#out-of-core-data")[Architecture].
