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

When the data do not fit in memory, they can stay in Parquet files or in a DuckDB table. Here `d` is a data frame and `"d.parquet"` a file with the same rows. The code does not change: only the data argument does. The rows stay in the database: products with the design run there, and only small results come back. Rows pass through R only for a variable that SQL cannot compute (see _What runs where_ below). This needs the DBI and duckdb packages.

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

The recipes show more on a database: #link("recipes/algebra.html#duckdb-and-parquet")[designs, algebra and columns], #link("fit/lm_xtx.html#on-a-database")[linear models], #link("fit/glm_xtx.html#on-a-database")[generalized linear models] and #link("fit/standard_errors.html#on-a-database")[robust standard errors].

= What runs where

A remote design holds no rows: it is the source, the plan of the design and the SQL of each variable. The diagram shows what crosses between the database and R when a design is made and used (`R/remote.R`, `R/remote_resolve.R` and `R/remote_sql.R` of `xtx`).

#calepin.chunk(
  echo: false,
  eval: true,
  results: "render",
  fig-width: "85%",
  fig-alt-text: "Flowchart of what runs in the database and in R for remote data. Each variable of the model is a SQL expression when SQL computes it. Otherwise, the input columns of a transformation with parameters fitted on the data are read into R once, and the variable is evaluated in R in batches into a temporary table, unless engine = 'sql', which is an error. R reads the levels of the factors, a sample of rows and the number of rows, and holds a remote design without rows. Sums and products are aggregates in the database, by factor cell, and only the cells come back. Results with one value per row are lazy SQL columns: read into R when their values are asked for, otherwise kept in the database as a view or a table.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 20, "rankSpacing": 26, "padding": 10}}}%%
flowchart TD
  call["design_matrix(f, data), lm_xtx(f, data), glm_xtx(f, family, data)<br/>with data a DuckDB connection or Parquet paths"] --> var{"for each variable of the model:<br/>does SQL compute it?"}
  var -- "yes: columns, factors,<br/>arithmetic, log(), exp(), ..." --> sql["A SQL expression<br/>over the source"]
  var -- no --> par{"parameters fitted<br/>on the data?<br/>(poly(), ns(), scale())"}
  par -- "yes: its input columns<br/>are read into R, once" --> eng
  par -- no --> eng
  eng{"engine<br/>= 'sql'?"}
  eng -- yes --> err(["Error"])
  eng -- no --> ev
  ev["Evaluated in R, in batches of chunk_size<br/>rows, into a temporary table that holds<br/>the columns of the data as well"] --> sql
  sql --> lev["Read into R: the distinct values of text columns (the levels<br/>of the factors), a sample of 2,000 rows, the number of rows"]
  lev --> des(["Remote design, in R: the source, the plan,<br/>the SQL of each variable. No rows."])
  des --> kind{"result with one<br/>value per row?"}
  kind -- "no: X'X, X'y, sums,<br/>grouped sums, a fit" --> agg["Aggregates in the database, by factor cell<br/>(or by pattern, when compressed)"]
  agg --> small(["In R: the cells, then the contrasts:<br/>a p × p matrix, a few numbers"])
  kind -- "yes: X b, fitted values,<br/>residuals, predictions" --> lazy["A lazy column: SQL that the<br/>queries reading it compute"]
  lazy --> ask{"values asked for?<br/>(as.vector(),<br/>as.data.frame())"}
  ask -- yes --> read(["Read into R"])
  ask -- no --> stay(["Stays in the database: a view for fitted()<br/>and predict(), a table with col_compute()"])
```
]

The response, `weights`, `offset` and `subset` of a fit are resolved like the variables of the model: in SQL when they have a translation, otherwise in R, in batches. A batch has `getOption("xtx.chunk_size", 250000)` rows. `as.matrix()` is the one operation that collects the rows of a design, and it refuses above 100,000 of them unless `force = TRUE`.

= Differences

- `model.frame()` is not available for a remote fit, and `model` is ignored: the data stay in the database (`fit$data$design` is the remote design of the fit).
- Results with one value per row are tables in the database, not vectors: `fitted()` (`.fitted`, `.resid`), `predict()` (`.fitted`; `se.fit` as a column `.se.fit` with attributes `df` and `residual.scale`; `.nonestim` instead of the attribute `"non-estim"`), and `residuals()`, a remote design.
- These tables have no row order: rows are matched to the data through its columns, which every table keeps.
- `compress = "auto"` decides from other evidence than in memory; the results are the same either way.
- Remote designs keep only the algebra promise: results agree with the in-memory computation up to rounding. `as.matrix()` refuses to collect more than 100,000 rows unless `force = TRUE`. Only DuckDB connections are supported. With infinite values in the data, `NaN` and `Inf` can land in other places than in the dense computation. See `?design_remote` for the details, and `?xtx.fit::remote_fits` for the fits on remote data.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
