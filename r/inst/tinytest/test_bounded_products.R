if (!at_home() || !requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("requires DuckDB at home")
}
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
log <- new.env()
opts <- options(xtx.sql_log = log)
DBI::dbExecute(con, "CREATE TABLE d(x INTEGER, z INTEGER, w DOUBLE)")
DBI::dbExecute(con, "INSERT INTO d VALUES (2, -1, 3), (0, 1, 5), (NULL, 1, 2)")
D <- design_matrix(~ x + z, con, table = "d")
X <- cbind(1, c(2, 0), c(-1, 1))
expect_equal(unname(crossprod(D, weights = with(D, w))), crossprod(X, c(3, 5) * X))
expect_false(grepl("isfinite(", tail(log$sql, 1), fixed = TRUE))
expect_identical(
    XtX:::xtx_sql_request(D, "moments", list(w = "s.w", gram = TRUE))$sql,
    XtX:::xtx_sql_moments(D, w = "s.w", sql_only = TRUE)
)
E <- design_matrix(~ I(x + 1), con, table = "d")
invisible(crossprod(E, weights = with(E, w)))
expect_true(grepl("isfinite(", tail(log$sql, 1), fixed = TRUE))

## Each value is finite, but squaring it first loses the result.
for (x in c(1e200, 1e-200)) {
    DBI::dbWriteTable(con, "extreme", data.frame(x = x, w = 1 / x), overwrite = TRUE)
    D <- design_matrix(~ 0 + x, con, table = "extreme")
    expect_equal(as.numeric(crossprod(D, weights = with(D, w))) / x, 1)
    expect_true(grepl("isfinite(", tail(log$sql, 1), fixed = TRUE))
}
options(opts)
DBI::dbDisconnect(con)
