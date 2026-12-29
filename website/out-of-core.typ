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

When the data do not fit in memory, they can stay in Parquet files or in a DuckDB table. Here `d` is a data frame and `"d.parquet"` a file with the same rows. The code does not change: only the data argument does. The rows stay in the database: products with the design run there, and only small results come back. This needs the DBI and duckdb packages in R and the duckdb package in Python, and only DuckDB connections are supported.

#calepin.setup(fenced-chunks: false)
#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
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
  ]
  #calepin.elements.tab("Python")[
#table(
  columns: (1fr, 1fr),
  [*In memory*], [*Out of core*],
  [```python
data = d
y = d.y
```],
  [```python
data = "d.parquet"
y = "y"
```],
  [```python
D = model_matrix("~ x + g", data, materializer=XtX.FormulaicMaterializer)
XX = D.crossprod()
np.linalg.solve(XX, D.T @ y)
```],
  [```python
D = model_matrix("~ x + g", data, materializer=XtX.FormulaicMaterializer)
XX = D.crossprod()
np.linalg.solve(XX, D.T @ y)
```],
)
  ]
]
#calepin.setup(fenced-chunks: true)

In Python, the response of a remote design is the name of a column of the table, a SQL expression of its columns, or a lazy column of the design such as `D.column("y") - D @ b` (see #link("#columns")[Columns]), because there is no vector to pass. The same code, run on both, gives the same results:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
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

A DuckDB table or view takes a connection and its name in place of the file. For the rows of a query, make a view of it, a temporary one for instance (`DBI::dbExecute(con, "CREATE TEMP VIEW v AS SELECT ...")`), and pass `table = "v"`:

```r
D <- design_matrix(y ~ x + g, con, table = "d")
all.equal(drop(solve(crossprod(D), crossprod(D, "y"))), run(d)$coef)
```
  ]
  #calepin.elements.tab("Python")[
```python
import os, tempfile
import duckdb
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

rng = np.random.default_rng(1)
d = pd.DataFrame({"x": rng.normal(size=1000), "g": rng.choice(list("abc"), 1000)})
d["y"] = d.x + (d.g == "b") + rng.normal(size=1000)
d["id"] = np.arange(1000)
d["w"] = rng.uniform(0.5, 2, 1000)

# the same rows, in a DuckDB table and in a Parquet file
con = duckdb.connect()
con.register("d_df", d)
con.execute("CREATE TABLE d AS SELECT * FROM d_df")
pq = os.path.join(tempfile.mkdtemp(), "d.parquet")
con.execute(f"COPY d TO '{pq}' (FORMAT PARQUET)")

def run(data, y):
    D = model_matrix("~ x + g", data, materializer=XtX.FormulaicMaterializer)
    XX = D.crossprod()
    return XX, D.mean(), np.linalg.solve(XX, D.T @ y)

[np.allclose(a, b) for a, b in zip(run(d, d.y), run(pq, "y"))]
run(pq, "y")[2]
```

Parquet paths are a string with globs, or a list of them. For the rows of a DuckDB table, view or query, pass `con.table("d")` or `con.sql("SELECT ...")` in place of the file:

```python
D = model_matrix("~ x + g", con.table("d"), materializer=XtX.FormulaicMaterializer)
np.allclose(np.linalg.solve(D.crossprod(), D.T @ "y"), run(d, d.y)[2])
```
  ]
]

= Other databases

DuckDB is the fastest choice for files and for data on your own machine. When the rows already live in another database, pass a connection to it with the name of a table or view: `design_matrix(y ~ x + g, con, table = "d")` in R, where `con` comes from `DBI::dbConnect()`, and `model_matrix("y ~ x + g", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})` in Python. XtX writes its statements for DuckDB and translates them.

#table(
  columns: (auto, 1fr, 1fr, 1fr),
  align: (left, left, left, left),
  [*Database*], [*R (DBI)*], [*Python*], [*Tested*],
  [PostgreSQL, Redshift], [RPostgres], [psycopg, SQLAlchemy], [R and Python, on PostgreSQL],
  [MySQL], [RMariaDB], [pymysql, SQLAlchemy], [R and Python],
  [MariaDB], [RMariaDB], [pymysql, SQLAlchemy], [R and Python],
  [SQLite], [RSQLite], [sqlite3], [R and Python],
  [Spark, Databricks], [sparklyr, odbc], [a PySpark session, databricks-sql], [Python, on Spark],
  [Trino, Presto, Athena], [noctua, RPresto], [trino, pyathena], [Python, on Trino],
  [SQL Server], [odbc], [pyodbc, SQLAlchemy], [Syntax only],
  [BigQuery], [bigrquery], [google-cloud-bigquery], [Syntax only],
)

Tested means that the results are those of the same rows in memory. For the last two rows only the syntax of the SQL is checked: compare a first result with the same computation in memory.

Some things differ from DuckDB:

- Functions that SQL does not compute, such as `poly()`, are an error. From DuckDB, R evaluates them.
- Rows are not grouped into distinct patterns before the products, because that is often slower there. The option `remote_compress` (`xtx.remote_compress` in R) set to true does it.
- MySQL, MariaDB and SQL Server have no infinity: a term that is infinite is an error there.
- SQLite, MySQL and MariaDB have no Boolean columns: true is the number 1.
- SQL expressions that you write are read as DuckDB's, then translated.

= Algebra in the database

The operations of the #link("operations.html")[Operations] page work as in memory. Where a vector would weight or group the rows, give a column name, a column of the design (`D.column(...)`, `D @ b`) or, in R, a `DBI::SQL()` expression:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
crossprod(D, weights = "w")             # X'WX, weighted by the column w
w <- with(D, w)
y <- with(D, y)
design_fuse({ list(xtwx = crossprod(D, w * D), xtwy = crossprod(D, w * y)) })
design_statistic(D, "sum", by = "g")    # sums by the values of g
D[DBI::SQL("x > 0"), ]                  # a remote design of the selected rows
```
  ]
  #calepin.elements.tab("Python")[
```python
D.crossprod(weights="w")                # X'WX, weighted by the column w
XtX.design_statistic(D, "sum", by = "g")  # sums by the values of g
g = XtX.design_groups(D, "g")           # a grouping by g, its levels read once
XtX.design_statistic(D, "mean", by=g, weights="w")  # reused: weighted means by g
D.sum(weights="w")                      # weighted column sums
w, y = D.column("w"), D.column("y")
with XtX.design_fuse() as out:
    out.output(xtwx=D.crossprod(weights=w), xtwy=D.T @ (w * y))
D.filter(D.column("x") > 0)             # a remote design of the selected rows
(D.column("w") * D).crossprod()         # scaled rows: X'S^2 X, with S.T @ y = X'S y
```
  ]
]

XtX computes direct products in SQL. For a row loss, use `design_reduce()` to process the response and design together in batches. To compute any operations with fewer scans, name them in one call of `design_fuse()`. See #link("fused-operations.html")[Fused operations].

In Python, rows are selected by a comparison of columns of the design (`D.filter()`): the filtered design keeps the columns, levels and contrasts of `D`, and only its row count is read. A design is scaled by a number or a column of the same design, never by an array, which has no row order to match. See #link("operations.html#r-and-python")[R and Python].

SQL computes factors, character and logical columns, numeric columns, interactions, and `log()`, `exp()`, `sqrt()` and `abs()`. In R, any other term, such as `poly()` or `splines::ns()`, is evaluated in R once, batch by batch, into a temporary table, which the design then reads like the others, and `summary()` shows which terms SQL computes. Python raises an error on such a term.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
summary(design_matrix(y ~ splines::ns(x, 3) + g, con, table = "d"))
```

To fit in R and score in the database, pass a fitted model (or a design) in place of the formula: its levels, contrasts and transformations are used.

```r
fit <- lm(y ~ x + g, d)
design_matrix(fit, con, table = "d") %*% coef(fit)
```
  ]
  #calepin.elements.tab("Python")[
Scoring new rows in the database is R only: a remote design is built from a formula, and `D @ b` takes the coefficients. Its model spec codes new data in a data frame: `D.model_spec.get_model_matrix(new) @ b`.

```python
b = np.linalg.solve(D.crossprod(), D.T @ "y")
D @ b
```
  ]
]

= Columns

A result with one value per row, such as `D %*% beta` (`D @ beta` in Python), is a column: a SQL expression over the rows, which nothing evaluates until a sum, a product or `as.vector()` (`np.asarray()`) asks for its values. `with(D, expr)` (`D.column(expr)`) makes a column from an expression over the data and, in R, other columns of the design. Remote rows have no order, so the values come with columns of the data that identify the rows: `as.data.frame()` in R and `to_frame()` in Python take `keep` for them. In R, `compute` stores a column in a table, so that later queries read it instead of computing it again:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
beta <- solve(crossprod(D), crossprod(D, "y"))
r <- with(D, y - D %*% beta)
r
head(as.data.frame(r, keep = "id", nm = "resid"))
r2 <- with(D, r^2, compute = TRUE)              # a temporary table
sum(r2)
rt <- with(D, r, compute = "resid", nm = "resid") # a permanent table
```
  ]
  #calepin.elements.tab("Python")[
```python
beta = np.linalg.solve(D.crossprod(), D.T @ "y")
r = D.column("y") - D @ beta
r
r.to_frame(keep = "id", nm = "resid").head()
np.mean(np.asarray(r) ** 2)
```
  ]
]

Columns side by side, `Z <- cbind(D, r)` (`XtX.column_stack([D, r])`), have the algebra of a matrix: `crossprod(Z)`, `Z %*% b` and `colSums(Z)` (`Z.T @ Z`, `Z @ b`, `Z.sum(axis=0)`), one query each. See #link("recipes/demeaning.html#several-variables-two-groupings-and-clustered-errors")[two-way fixed effects with clustered errors] written with them.

The Python columns have arithmetic, comparisons, `np.maximum()`, `np.minimum()`, `XtX.where()`, `sum()`, `mean()`, `min()`, `max()` and `exp`, `log`, `sqrt` and `abs`; the rest of the R column functions are listed in #link("operations.html#r-and-python")[R and Python].

A column is valid while its connection is open: the views and temporary tables it reads belong to the session of the connection. To keep values, store them in a permanent table with `compute = "name"` (R), or read them into memory.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]

#calepin.chunk(echo: false, results: "hide")[
```python
con.close()
```
]

The recipes show a whole estimator on a database: #link("recipes/standard_errors.html#on-a-database")[robust standard errors].

= Larger data

This section is R only (see #link("operations.html#r-and-python")[R and Python]).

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

DuckDB may use up to 80% of the RAM by default. On a small or busy machine, cap it with `memory_limit` on a connection of your own, and pass the files as a view: `DBI::dbExecute(con, "CREATE TEMP VIEW big AS SELECT * FROM read_parquet('big.parquet')")`, then `design_matrix(f, con, table = "big")`. DuckDB then spills to a folder in R's temporary directory when it needs to, which needs free disk space (`temp_directory` chooses another).

When the data fit comfortably in memory, a data frame is faster: an in-memory computation needs room for the data and a few times their size. Out-of-core data are for files larger than memory, or for when memory must stay bounded.

= Differences

- Remote compression is off by default. Request it for a block with `compress = TRUE` in R or `compress=True` in Python, or set the standalone policy (R: `options(xtx.remote_compress = )`; Python: `XtX.options(remote_compress=)`, or `materializer_params={"compress": ...}` for one design; see #link("architecture.html#compression")[Compression]); the results are the same either way.
- A string where a column is expected: in R it is always the name of a column, and SQL is marked with `DBI::SQL()`; in Python it is a column if one has exactly that name, and SQL otherwise. Names are quoted, whatever characters they hold. Formulas, `with()` expressions and SQL expressions are code that runs with your rights: see #link("architecture.html#trusted-input")[Trusted input].
- `within()` in R and `D.model_spec.get_model_matrix(data)` in Python, which give a design new values of its variables, work only in memory: to score other values in the database in R, put them in a table and apply the design to it (`design_matrix(D, con, table = )`).
- In R, variables without a SQL translation are evaluated in R, in batches of `getOption("xtx.chunk_size", 250000)` rows. `as.matrix()` refuses to collect more than 100,000 rows (the option `xtx.remote_max_rows`) unless `force = TRUE`.
- Missing values: rows with a missing value in a variable of the formula are dropped, as in memory. In R, SQL `NULL` in a column is `NA`, and a sum returns `NA` where `sum()` does; in Python it is `nan`.
- Remote designs keep only the algebra promise: results agree with the in-memory computation up to rounding. With infinite values in the data, `NaN` and `Inf` can land in other places than in the dense computation. See the remote-data sections of `?design_matrix`.

How the SQL is built, and when the rows are compressed, is in #link("architecture.html#out-of-core-data")[Architecture].
