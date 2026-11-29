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
f <- y ~ x + g
D <- design_matrix(f, data)
crossprod(D)
fit <- lm_xtx(f, data)
coef(fit)
```],
  [```r
f <- y ~ x + g
D <- design_matrix(f, data)
crossprod(D)
fit <- lm_xtx(f, data)
coef(fit)
```],
)
#calepin.setup(fenced-chunks: true)

The same code, run on both, gives the same results:

```r
library(xtx)
library(xtx.fit)
set.seed(1)
d <- data.frame(x = rnorm(1000), g = sample(c("a", "b", "c"), 1000, TRUE))
d$y <- d$x + (d$g == "b") + rnorm(1000)

# the same rows, in a Parquet file
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
pq <- file.path(tempdir(), "d.parquet")
invisible(DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT PARQUET)", pq)))

run <- function(data) {
    f <- y ~ x + g
    D <- design_matrix(f, data)
    fit <- lm_xtx(f, data)
    list(crossprod = crossprod(D), coef = coef(fit), vcov = vcov(fit))
}
all.equal(run(d), run(pq))
run(pq)$coef
```

A DuckDB table takes a connection and the name of the table (or a `sql` query) in place of the file:

```r
fit <- lm_xtx(y ~ x + g, con, table = "d")
all.equal(coef(fit), run(d)$coef)
```

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]

The recipes show more on a database: #link("recipes/algebra.html#duckdb-and-parquet")[designs, algebra and columns], #link("fit/lm_xtx.html#on-a-database")[linear models], #link("fit/glm_xtx.html#on-a-database")[generalized linear models] and #link("recipes/standard_errors.html#on-a-database")[robust standard errors].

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

A linear model on the 100 million rows is one pass over the file, which keeps only a few sums:

```r
tic("lm_xtx()")
fit <- lm_xtx(y ~ x1 + x2 + x3, pq)
toc()
```

With individual and year fixed effects, the fit takes more time and memory, because it estimates one effect per individual: DuckDB groups the 100 million rows by individual into a table of 10 million rows of sums, the effects of the individuals are eliminated from those sums, and the fit makes a second pass over the rows to refine the coefficients from the residuals.

```r
tic("lm_xtx(), fixed effects")
fit_fe <- lm_xtx(y ~ x1 + x2 + x3 | id + year, pq)
toc()

coef(fit_fe)
```

#calepin.chunk(echo: false, results: "hide")[
```r
# peak memory of a fresh R process (R and DuckDB) during each fit, from
# /proc on Linux: a fit run after another in the same process would reuse
# memory that the allocator kept, so each runs on its own
peak <- function(task) callr::r(function(task, pq) {
    suppressMessages(library(xtx.fit))
    mb <- function(key) as.numeric(gsub("[^0-9]", "", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024
    start <- mb("VmRSS")
    f <- y ~ x1 + x2 + x3
    sql <- paste0("SELECT * FROM read_parquet('", pq, "')")
    if (task == "lm") lm_xtx(f, pq)
    if (task == "fe") lm_xtx(update(f, . ~ . | id + year), pq)
    if (task == "cap") {
        con <- DBI::dbConnect(duckdb::duckdb(config = list(memory_limit = "2GB")))
        lm_xtx(update(f, . ~ . | id + year), con, sql = sql)
    }
    mb("VmHWM") - start
}, list(task, pq))
mem <- list(lm = peak("lm"), fe = peak("fe"), cap = peak("cap"))
```
]

#calepin.chunk(echo: false, results: "typst")[
```r
gb <- function(mb) if (mb >= 1024) sprintf("%.1f GB", mb / 1024) else sprintf("%s MB", format(round(mb), big.mark = ","))
cat(sprintf("Run on its own, each fit raised the memory of the R process (R and DuckDB) by %s at its peak for the linear model, and by %s with fixed effects.\n",
            gb(mem$lm), gb(mem$fe)))
```
]

DuckDB may use up to 80% of the RAM by default, and with fixed effects it uses it to group the rows by individual. On a small or busy machine, cap it with `memory_limit` on the connection: DuckDB then spills to a folder in R's temporary directory, which needs free disk space (`temp_directory` chooses another), and the fit takes longer.

```r
con <- DBI::dbConnect(duckdb::duckdb(config = list(memory_limit = "2GB")))
tic("lm_xtx(), fixed effects, memory_limit = 2GB")
fit_cap <- lm_xtx(y ~ x1 + x2 + x3 | id + year, con,
                  sql = paste0("SELECT * FROM read_parquet('", pq, "')"))
toc()
DBI::dbDisconnect(con)
all.equal(coef(fit_cap), coef(fit_fe))
```

#calepin.chunk(echo: false, results: "typst")[
```r
cat(sprintf("With the cap, the fit raised the memory of the R process by %s at its peak.\n", gb(mem$cap)))
```
]

When the data fit comfortably in memory, a data frame is faster: an in-memory fit needs room for the data and a few times their size. Out-of-core data are for files larger than memory, or for when memory must stay bounded. The #link("fit/fixed_effects.html#at-scale")[fixed effects benchmark] compares the two at 10 and 50 million rows.

= Differences

- `model.frame()` is not available for a remote fit, and `model` is ignored: the data stay in the database (`fit$data$design` is the remote design of the fit).
- Results with one value per row are tables in the database, not vectors: `fitted()` (`.fitted`, `.resid`), `predict()` (`.fitted`; `se.fit` as a column `.se.fit` with attributes `df` and `residual.scale`; `.nonestim` instead of the attribute `"non-estim"`), and `residuals()`, a remote design.
- These tables have no row order: rows are matched to the data through its columns, which every table keeps.
- `compress = "auto"` decides with rules of its own on a database (see #link("architecture.html#compression")[Compression]); the results are the same either way.
- Variables, responses, `weights`, `offset` and `subset` without a SQL translation are evaluated in R, in batches of `getOption("xtx.chunk_size", 250000)` rows. `as.matrix()` refuses to collect more than 100,000 rows unless `force = TRUE`.
- Missing values follow R: SQL `NULL` is `NA`, and a sum returns `NA` where `sum()` does.
- Remote designs keep only the algebra promise: results agree with the in-memory computation up to rounding. With infinite values in the data, `NaN` and `Inf` can land in other places than in the dense computation. See `?design_remote` for the details, and `?xtx.fit::remote_fits` for the fits on remote data.

How the SQL is built, and when the rows are compressed, is in #link("architecture.html#out-of-core-data")[Architecture].

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
