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
    expect_equal(sort(as.vector(XtX:::design_column(D, "RowID")), na.last = TRUE), sort(d$RowID, na.last = TRUE))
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

frame <- XtX:::design_frame
expect_equal(nrow(frame(~ x, con, table = "exprs", subset = a > 0, engine = "sql")$x), 1)
expect_equal(nrow(frame(~ x, con, table = "exprs", subset = !(a < 0), engine = "sql")$x), 1)
expect_equal(nrow(frame(~ x, con, table = "exprs", subset = is.na(a), engine = "sql")$x), 2)
expect_equal(nrow(suppressMessages(frame(~ x, con, table = "exprs", subset = b == 1))$x), 1)
expect_equal(nrow(suppressMessages(frame(~ x, con, table = "exprs", subset = b %in% c(1, 3)))$x), 1)
expect_error(frame(~ x, con, table = "exprs", subset = x > 1 && x < 4, engine = "sql"), "cannot compute")

e <- quote(x)
for (i in seq_len(6)) e <- call("log1p", e)
sql <- XtX:::xtx_sql_num(e, c(x = "integer"), con)$sql
expect_true(nchar(sql, type = "bytes") < 3000)
f <- stats::as.formula(call("~", e))
expect_equal(crossprod(design_matrix(f, con, table = "exprs", engine = "sql")), crossprod(design_matrix(f, d)))
test_con_done(con)
