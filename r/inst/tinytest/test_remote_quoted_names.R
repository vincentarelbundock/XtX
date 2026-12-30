## The name of a column, plain, a keyword or with quotes, changes neither
## the results nor the work of a block that squares it.
if (!at_home() || !requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("requires DuckDB at home")
}
library(XtX)
source("helpers.R")
con <- test_con()
names <- c("yy", "year", "my y", "a\"b")
y <- c(1, 2, 4, 8)
d <- data.frame(x = 1:4, y, y, y, y)
names(d)[-1L] <- names
DBI::dbWriteTable(con, "d", d)
D <- design_matrix(~x, con, table = "d")
runs <- lapply(names, function(name) {
    record_queries(design_fuse({
        v <- eval(call("with", quote(D), as.name(name)))
        list(xy = crossprod(D, v), squares = sum(v^2), yy = crossprod(v), total = sum(v))
    }))
})
sums <- vapply(runs, function(r) {
    lengths(regmatches(tail(r$log$sql, 1L), gregexpr("sum(", tolower(tail(r$log$sql, 1L)), fixed = TRUE)))
}, 1L)
expect_true(sums[1L] > 0L)
expect_equal(sums, rep(sums[1L], length(names)))
for (r in runs) {
    expect_equal(unname(drop(r$value$xy)), c(sum(y), sum(d$x * y)))
    expect_equal(c(r$value$squares, r$value$yy, r$value$total), c(sum(y^2), sum(y^2), sum(y)))
}

## a square of one column is a product
two <- XtX:::xtx_sql_double(2)
expect_equal(
    XtX:::xtx_sql_fn("pow", c('CAST(s."a""b" AS DOUBLE)', '((CAST(s."x" AS DOUBLE)))'), two),
    c('(CAST(s."a""b" AS DOUBLE) * CAST(s."a""b" AS DOUBLE))', '(((CAST(s."x" AS DOUBLE))) * ((CAST(s."x" AS DOUBLE))))')
)
## an expression that is not one column is not duplicated
other <- c('CAST(s."a" AS DOUBLE) + CAST(s."b" AS DOUBLE)', 'CAST(s."a" AS VARCHAR)', 'random()', 'CAST(s."a')
for (e in other) expect_equal(XtX:::xtx_sql_fn("pow", e, two), sprintf("pow(%s, %s)", e, two))
test_con_done(con)
