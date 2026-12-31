## SQL and R must agree on the rows retained by formula and subset expressions.
if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)
con <- test_con()

d <- data.frame(
    x = 1:4, a = c(1, NaN, -3, NA), b = c("1", "01", "2", "03"),
    e = c(NA, 0, 2, 0), RowID = c(1, NA, 1, 4), `__XTX_ROW` = 4:1, check.names = FALSE
)
DBI::dbWriteTable(con, "exprs", d)
DBI::dbExecute(con, "CREATE VIEW expr_view AS SELECT * FROM exprs")
shift <- function(x) x + 1
for (table in c("exprs", "expr_view")) {
    ## The extra column RowID, including its NULLs, is entirely unrelated
    ## to the order in which R evaluates a batch.
    D <- suppressMessages(design_matrix(~ shift(x), con, table = table, chunk_size = 2))
    expect_equal(nrow(D), 4)
    expect_equal(crossprod(D), crossprod(design_matrix(~ shift(x), d)))
    expect_equal(sort(as.vector(as.matrix(XtX:::design_column(D, "RowID"))), na.last = TRUE), sort(d$RowID, na.last = TRUE))
}

local({
    log <- shift
    D <- suppressMessages(design_matrix(~ I(log(x) * 2), con, table = "exprs"))
    expect_equal(crossprod(D), crossprod(design_matrix(~ I(log(x) * 2), d)))
    expect_error(design_matrix(~ log(x), con, table = "exprs", engine = "sql"), "cannot compute")
})

for (f in list(~ I(a^0), ~ I(1^a), ~ I(a^e))) {
    D <- design_matrix(f, con, table = "exprs", engine = "sql")
    expect_equal(crossprod(D), crossprod(design_matrix(f, d)))
}

frame <- XtX:::xtx_frame_remote
expect_equal(nrow(frame(~ x, con, table = "exprs", subset = a > 0, engine = "sql")$x), 1)
expect_equal(nrow(frame(~ x, con, table = "exprs", subset = !(a < 0), engine = "sql")$x), 1)
expect_equal(nrow(frame(~ x, con, table = "exprs", subset = is.na(a), engine = "sql")$x), 2)
expect_equal(nrow(suppressMessages(frame(~ x, con, table = "exprs", subset = b == 1))$x), 1)
expect_equal(nrow(suppressMessages(frame(~ x, con, table = "exprs", subset = b %in% c(1, 3)))$x), 1)
expect_error(frame(~ x, con, table = "exprs", subset = x > 1 && x < 4, engine = "sql"), "cannot compute")

## A condition selects the rows of subset(), and as a column has the values
## of R, whichever side of a comparison is NaN, NA or infinite.
v <- c(-Inf, 1, 2, NaN, NA, Inf)
cd <- expand.grid(a = v, b = v)
cd$id <- seq_len(nrow(cd))
cd$k <- c(NA, 1:4)[cd$id %% 5 + 1]
cd$l <- c(TRUE, FALSE, NA)[cd$id %% 3 + 1]
DBI::dbWriteTable(con, "conditions", cd)
types <- XtX:::xtx_source(con, "conditions")$types
leaf <- c(
    outer(c("a %s b", "a %s 1", "1 %s b", "a * 0 %s b", "k %s 2", "a %s k"), c("==", "!=", "<", "<=", ">", ">="),
          function(x, op) sprintf(x, op)),
    "a %in% c(1, 2)", "is.na(a)", "is.na(k)", "l"
)
pairs <- sprintf(c("(%s) & (%s)", "(%s) | !(%s)", "!((%s) & (%s))", "!((%s) | !(%s))"), leaf, rev(leaf))
for (s in c(leaf, sprintf("!(%s)", leaf), pairs)) {
    e <- str2lang(s)
    r <- eval(e, cd)
    f <- XtX:::xtx_sql_bool(e, types, con, filter = TRUE)$sql
    expect_identical(DBI::dbGetQuery(con, sprintf("SELECT id FROM conditions AS s WHERE %s ORDER BY id", f))$id, which(r), info = s)
    f <- XtX:::xtx_sql_bool(e, types, con)$sql
    expect_identical(DBI::dbGetQuery(con, sprintf("SELECT %s AS v FROM conditions AS s ORDER BY id", f))$v, r, info = s)
}
## DuckDB compares the column of a filter itself, whose range it knows for
## each block of rows, not an expression of it.
D <- frame(~ x, con, table = "exprs", subset = a > 0)$x
expect_false(any(grepl("END\\s*>", DBI::dbGetQuery(con, paste("EXPLAIN", D$src$select))$explain_value)))

## Row numbers with gaps, as in an attached table numbered by its key: the
## batches do not step through the gaps.
DBI::dbExecute(con, "CREATE TABLE gaps AS SELECT i::DOUBLE AS x, i AS k FROM range(300000) AS t(i)")
DBI::dbExecute(con, "DELETE FROM gaps WHERE x BETWEEN 2 AND 299997")
expect_equal(DBI::dbGetQuery(con, "SELECT MAX(rowid) AS hi FROM gaps")$hi, 299999)
local({
    setTimeLimit(elapsed = 10, transient = TRUE)
    on.exit(setTimeLimit())
    D <- suppressMessages(design_matrix(~ shift(x), con, table = "gaps", chunk_size = 1))
    expect_equal(crossprod(D), crossprod(design_matrix(~ shift(x), data.frame(x = c(0, 1, 299998, 299999)))))
})

e <- quote(x)
for (i in seq_len(6)) e <- call("log1p", e)
sql <- XtX:::xtx_sql_num(e, c(x = "integer"), con)$sql
expect_true(nchar(sql, type = "bytes") < 3000)
f <- stats::as.formula(call("~", e))
expect_equal(crossprod(design_matrix(f, con, table = "exprs", engine = "sql")), crossprod(design_matrix(f, d)))

## A misspelt variable: an error that names it, before any query of the design.
log <- new.env()
old <- options(xtx.sql_log = log)
for (table in c("exprs", "expr_view")) {
    expect_error(design_matrix(~ x + gendre, con, table = table), "^object 'gendre' not found$")
}
expect_null(log$sql)
options(old)
test_con_done(con)

## A constant of R in `subset` is sent with the condition: the data are not
## read. The value is that of R when the design is made.
if (requireNamespace("duckdb", quietly = TRUE)) local({
    con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
    on.exit(DBI::dbDisconnect(con, shutdown = TRUE))
    d <- data.frame(y = 1:8, x = c(1, 2, 3, NaN, 5, 6, 7, NA), g = rep(c("a", "b", "c", NA), 2), day = as.Date("2020-01-01") + 0:7, x0 = 3)
    DBI::dbWriteTable(con, "d", d)
    x0 <- 100
    cut0 <- c("50%" = 2)
    keep <- c(2, 5, 6)
    names <- c("a", "c")
    one <- "b"
    when <- "2020-01-03"
    from <- as.Date("2020-01-03")
    minus <- function(x) -x
    count <- function(condition, ...) nrow(eval(bquote(design_matrices(y ~ 1, con, table = "d", subset = .(condition), ...)))$x)
    for (condition in expression(x > cut0, x > cut0 & g == one, !(x <= cut0), x %in% keep, !(x %in% keep), g %in% names, g != one,
        x > x0, x > -cut0 + 4, cut0 < x, day >= when, day >= from, is.na(x) | x > cut0)) {
        expect_equal(count(condition, engine = "sql"), sum(eval(condition, d), na.rm = TRUE), info = deparse(condition))
    }
    ## others go to R as before: a function, a vector, a missing value, a long vector
    none <- NA_real_
    f <- factor("b")
    many <- c(keep, 1e4 + 1:2000)
    for (condition in expression(minus(x) < -cut0, x > none | x == 2, g == f, x %in% many)) {
        expect_equal(suppressMessages(count(condition)), sum(eval(condition, d), na.rm = TRUE), info = deparse(condition))
    }
    expect_error(count(quote(x > keep)))
})
