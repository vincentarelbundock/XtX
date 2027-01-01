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

When the data do not fit in memory, they can stay in Parquet files or in a database. Only the data argument of the design changes. The rows stay where they are, the database computes the products, and small results come back. The guides for #link("r.html#databases-and-parquet-files")[R] and #link("python.html#databases-and-parquet-files")[Python] show the operations. This page is about the databases, their differences, and large files.

The same function works on a data frame and on a Parquet file. The database can sum the rows in a different order, so rounding can differ.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
set.seed(1)
d <- data.frame(x = rnorm(1000), g = sample(c("a", "b", "c"), 1000, TRUE))
d$y <- d$x + (d$g == "b") + rnorm(1000)

con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
pq <- file.path(tempdir(), "d.parquet")
invisible(DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT PARQUET)", pq)))

ols <- function(data) {
    D <- design_matrix(y ~ x + g, data)
    drop(solve(crossprod(D), crossprod(D, with(D, y))))
}
all.equal(ols(d), ols(pq))
ols(pq)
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

con = duckdb.connect()
pq = os.path.join(tempfile.mkdtemp(), "d.parquet")
_ = con.execute(f"COPY d TO '{pq}' (FORMAT PARQUET)")

def ols(data):
    D = model_matrix("~ x + g", data, materializer=XtX.FormulaicMaterializer)
    return np.linalg.solve(D.crossprod(), D.T @ D.column("y"))

np.allclose(ols(d), ols(pq))
ols(pq)
```
  ]
]

= Other databases

DuckDB is the default, and the fastest choice for files and for data on your own machine. It needs the packages DBI and duckdb in R, and duckdb in Python. When the rows already live in another database, pass a connection to it with the name of a table or view: `design_matrix(y ~ x + g, con, table = "d")` in R, where `con` comes from `DBI::dbConnect()`, and `model_matrix("~ x + g", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"})` in Python. XtX writes its statements for DuckDB and translates them.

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
  [BigQuery], [bigrquery], [google-cloud-bigquery], [Syntax only],
)

Tested means that the results are those of the same rows in memory. For BigQuery only the syntax of the SQL is checked: compare a first result with the same computation in memory. SQL Server is not supported.

What differs from DuckDB:

- Terms that SQL does not compute, such as `poly()`, are an error in R too.
- MySQL and MariaDB have no infinity: a term that is infinite, such as a division by zero, is an error there.
- SQLite, MySQL and MariaDB have no Boolean columns: true is the number 1.
- SQLite has no `NaN`. With infinite values in the data, a product of infinity and zero is left out of a sum there, where the other databases give `NaN`.
- In SQLite, a column without a declared type, such as an expression in a view, is numeric or text according to its first value. Text in a numeric column, such as `NA` or an empty string from a CSV file, is an error: store `NULL` for a missing value.
- MySQL cannot read a temporary table twice in one statement. On a table that you made with `CREATE TEMPORARY TABLE`, a product that groups by several sets of factors can therefore stop with "Can't reopen table". Use an ordinary table. The temporary tables that XtX makes are not affected.
- MySQL before 8.0.19 does not work: it lacks the #link("https://dev.mysql.com/doc/refman/8.0/en/values.html")[`VALUES`] statement.
- SQL expressions that you write are read as DuckDB's, then translated.

= What to know about remote rows

- *Order.* The rows of a table have no order. Results with one value per row are therefore columns of the design, and not vectors. To read them, ask for columns that identify the rows with `keep`. For the same reason, an expression in R that pairs several values with the rows is an error: `with(D, y * v)`, or the term `I(x * v)`, with a vector `v`. Store the values in a column of the table. Lookups and parameters work, such as `x %in% v`, `tab[g]` and the term `cut(x, breaks = v)`.
- *Missing values.* Rows with a missing value in a variable of the formula are left out, as in memory. In R, `na.action = na.pass` keeps them and `na.fail` makes them an error. Python always leaves them out. In a column of the table, a missing value makes a sum `NA` in R and `nan` in Python.
- *Groups.* All statistics have their groups in the same order: numbers by value, text in the C locale (upper case before lower case), and a DuckDB `ENUM` as its type declares it. In Python the declared order is that of `design_groups(R, "e")`, while `design_statistic(R, by="e")` sorts the values. A missing key is an error. Select rows with a key first. In R, a key that would be rounded, such as a `BIGINT` from $2^53$ or a `DECIMAL` with many digits, has text levels with all the digits.
- *Strings.* Where a column is expected, a string is its name in R, and SQL is marked with `DBI::SQL()`. In Python, a string that is a single name is a column, and any other string is SQL, unless a column has exactly that name. In such SQL, `log()` has base 10: write `ln()`. A name that is not a column is an error that says so, in both languages, also when only the case differs, as `"WAGE"` for `wage`. Formulas and SQL are code that runs with your rights: see #link("#trusted-input")[Trusted input].
- *Changes.* Each product reads the table again, so its rows must stay the same while the design is in use. A product that counts another number of rows than an earlier one is an error, and so is a new level of a factor in a product, a sum, a mean or a column such as `D %*% b` in R and `D @ b` in Python. Other changes that keep the number of rows are not seen. A design keeps the table that its name meant when it was made, and the files of a relative path, also after a new temporary table of the same name or a change of the working directory. A design on a DuckDB view or query stops with an error when a temporary table or view made later, or a change of schema with `USE`, gives another meaning to a table that it reads. A DuckDB view or query that draws a sample or calls a random function is an error: store its rows in a table first.
- *Connections.* Designs and columns are valid while the connection is open. In Python, an engine of SQLAlchemy lends a connection for each statement: a design on an engine holds none between two statements, and can serve several threads.
- *Stored columns.* In R, `with(D, expr, compute = "name")` stores a column in a permanent table, which stays when the connection closes. An existing table is an error, unless `overwrite = TRUE`. DuckDB, PostgreSQL, SQLite, MySQL and MariaDB replace the table in one step: other sessions see the old table or the new one. Spark, Trino and BigQuery do not. XtX writes the new table under another name, then renames the two, so for a moment no table has the name, and a query of another session can fail.
- *Views of `qr()`.* In R, each call of `qr.fitted()`, `qr.resid()`, `qr.qy()` or `qr.Q()` on a database makes a temporary view (a temporary table on MySQL and MariaDB). XtX does not drop it: it stays until the connection closes. Until then PostgreSQL refuses to drop the table that it reads. In a loop, compute the residuals with `with(D, y - D %*% b)`, which makes no view.
- *Rounding.* Results agree with those in memory up to rounding. With infinite values in the data, `NaN` and infinity can appear in other places than in memory. For nearly collinear columns, use `qr()` instead of solving with $X^top X$.

= Trusted input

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

Names are always quoted as SQL identifiers: a name with double quotes, semicolons, spaces, keywords, backticks or non-ASCII characters refers to that column and is never read as SQL. In a formula such a name is written in backticks, in R and in Python. Python refuses a name or SQL text with an embedded NUL character, which the C core cannot pass on. Levels become SQL string constants, with single quotes doubled. Parquet paths become string constants in the same way.

In Python a string is a column if a column has exactly that name. Any other string is SQL, except a single name: it is an error that says that there is no such column, so a misspelt name is not run as SQL. In R a string is always a name, and SQL must be marked with `DBI::SQL()`.

XtX adds columns to its own queries, with names that start with `__xtx_` or `xtx_`. In R, `keep =` refuses columns whose names start with `__xtx_`.

= Larger data

The example is in R. It uses a Parquet file with 100 million rows, written by DuckDB itself, so that R never holds the data. It is a panel: 10 million individuals, each observed 10 times, once a year. The file is written in a separate R process.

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

DuckDB computes the cross-products on the 100 million rows and returns the sums needed for the solve. Here `X'X` and `X'y` are separate calls. Sums by group also run in DuckDB.

```r
D <- design_matrix(y ~ x1 + x2 + x3, pq)
XtX <- crossprod(D)
drop(solve(XtX, crossprod(D, "y")))
design_statistic(D, "sum", by = "year")
```

DuckDB may use up to 80% of the RAM by default. On a small or busy machine, cap it with `memory_limit` on a connection of your own, and pass the files as a view: `DBI::dbExecute(con, "CREATE TEMP VIEW big AS SELECT * FROM read_parquet('big.parquet')")`, then `design_matrix(f, con, table = "big")`. DuckDB then spills to a folder in R's temporary directory when it needs to, which needs free disk space (`temp_directory` chooses another).

When the data fit comfortably in memory, a data frame is faster: an in-memory computation needs room for the data and a few times their size. Out-of-core data are for files larger than memory, or for when memory must stay bounded.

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

The recipes show whole estimators on a #link("recipes.html#databases")[database]. How the SQL is built is in #link("architecture.html#databases")[Architecture].
