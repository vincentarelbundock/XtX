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

## Single-row extreme products, including cases where both a*b and
## w*a are outside the normal range. Powers of two give exact answers.
con <- DBI::dbConnect(duckdb::duckdb())
exponents <- rbind(
    c(-1074, 51, 51), c(51, -1074, 1023), c(-1074, 51, 1023),
    c(1, 1023, -1074), c(1023, 1, -1074), c(700, 700, -1000),
    c(-700, -700, 1000), c(-512, -512, -50), c(-900, -900, 726)
)
rows <- data.frame(a = 2^exponents[,1], b = 2^exponents[,2], w = -2^exponents[,3])
DBI::dbWriteTable(con, "d", rows)
for (v in c("a", "b")) {
    p <- XtX:::xtx_sql_prod("a", "w", v)
    res <- DBI::dbGetQuery(con, paste("SELECT", p, "AS value FROM d"))$value
    power <- exponents[,1] + exponents[,if (v == "a") 1 else 2] + exponents[,3]
    expect_identical(res, -2^power)
}
DBI::dbDisconnect(con)
