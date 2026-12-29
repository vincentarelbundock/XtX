if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
source("helpers.R")
library(XtX)

con <- test_con()
d <- data.frame(x = rep(c(1L, 3L, NA_integer_), 1200), z = seq_len(3600) / 7, y = seq_len(3600))
DBI::dbWriteTable(con, "numeric_rows", d)
DBI::dbExecute(con, "CREATE VIEW v AS SELECT * FROM numeric_rows")
X <- model.matrix(~ x + z, d)
log <- new.env(parent = emptyenv())
old <- options(xtx.sql_log = log)

## The schema suffices until a reduction, which supplies the complete-case
## count even when the product does not include an intercept.
D <- design_matrix(~ x + z, con, table = "v")
expect_null(log$sql)
expect_null(D$src$holder$rowid)
y <- with(D, y)
expect_equal(design_fuse({crossprod(cbind(D, y))}), crossprod(cbind(X, y = d$y[!is.na(d$x)])))
expect_equal(nrow(y), nrow(X))
expect_equal(nrow(D), nrow(X))
expect_equal(length(log$sql), 1L)
expect_null(D$src$holder$rowid)
expect_null(XtX:::xtx_remote_base_table(D$src))
expect_false(D$src$holder$rowid)

log$sql <- NULL
D <- design_matrix(~ 0 + x + z, con, table = "numeric_rows")
expect_null(log$sql)
expect_equal(crossprod(D), crossprod(X[, -1]))
expect_equal(nrow(D), nrow(X))
expect_equal(length(log$sql), 1L)

log$sql <- NULL
D <- design_matrix(~ x + z, con, table = "numeric_rows")
expect_equal(colMeans(D), colMeans(X))
expect_equal(nrow(D), nrow(X))
expect_equal(length(log$sql), 1L)

log$sql <- NULL
D <- design_matrix(~ x + z, con, table = "numeric_rows")
expect_equal(dim(D), dim(X))
expect_equal(nrow(with(D, y)), nrow(X))
expect_equal(length(log$sql), 1L)

DBI::dbExecute(con, "CREATE VIEW empty_rows AS SELECT * FROM numeric_rows WHERE x IS NULL")
D <- design_matrix(~ x, con, table = "empty_rows")
expect_equal(nrow(D), 0)
expect_true(all(crossprod(D) == 0))

log$sql <- NULL
D <- design_matrix(~ x + z, con, table = "numeric_rows")
result <- design_fuse({
    n <- nrow(D)
    p <- ncol(D)
    list(d = dim(D), df = n - p, second = crossprod(D) / n)
})
expect_equal(result$d, dim(X))
expect_equal(result$df, nrow(X) - ncol(X))
expect_equal(result$second, crossprod(X) / nrow(X))
expect_equal(length(log$sql), 1L)

log$sql <- NULL
D <- design_matrix(~ x + z, con, table = "numeric_rows")
expect_equal(design_fuse({ncol(D)}), ncol(X))
expect_null(log$sql)
expect_equal(design_fuse({nrow(D)}), nrow(X))
expect_equal(length(log$sql), 1L)
## Only one query to learn a character factor, using the same filter
## as the product. A level found only on excluded rows is absent.
cars <- transform(mtcars, f = as.character(cyl), flag = (am == 1))
cars$f[1] <- "absent"
cars$wt[1] <- NA_real_
DBI::dbWriteTable(con, "cars", cars)
log$sql <- NULL
D <- design_matrix(~ wt * f + flag, con, table = "cars")
copy <- D
expect_null(log$sql)
M <- model.matrix(~ wt * f + flag, na.omit(cars))
expect_identical(colnames(D), colnames(M))
expect_equal(length(log$sql), 1L)
expect_true(startsWith(log$sql, "SELECT DISTINCT"))
expect_identical(colnames(copy), colnames(M))
expect_equal(crossprod(copy), crossprod(M))
expect_equal(nrow(D), nrow(M))
expect_equal(length(log$sql), 2L)

## A schema determines the width of a logical predictor or SQL expression.
log$sql <- NULL
D <- design_matrix(~ flag + I(wt^2), con, table = "cars")
expect_null(log$sql)
expect_equal(crossprod(D), crossprod(model.matrix(~ flag + I(wt^2), cars)))
expect_equal(length(log$sql), 1L)

## Known R transformations are learned once, the first time they are used.
for (fo in list(~ poly(mpg, 2), ~ splines::ns(mpg, 3), ~ scale(mpg))) {
    log$sql <- NULL
    D <- suppressMessages(design_matrix(fo, con, table = "cars"))
    expect_null(log$sql)
    M <- model.matrix(fo, cars)
    expect_equal(crossprod(D), crossprod(M))
    log$sql <- NULL
    expect_equal(crossprod(D), crossprod(M))
    expect_equal(length(log$sql), 1L)
}
expect_error(design_matrix(~ poly(mpg, 2), con, table = "cars", engine = "sql"), "SQL engine")
options(old)
DBI::dbDisconnect(con, shutdown = TRUE)

## The intercept supplies n, and only the extra response needs a NULL check.
con <- test_con()
DBI::dbWriteTable(con, "aug", data.frame(x = c(1, 2, 3, NA), y = c(2, 4, NA, 5)))
D <- design_matrix(~ x, con, table = "aug")
log <- new.env()
old <- options(xtx.sql_log = log)
y <- with(D, y)
out <- design_fuse({list(S = crossprod(cbind(D, y)), n = nrow(D))})
expect_equal(out$n, 3)
expect_equal(unname(out$S), crossprod(cbind(1, 1:3, c(2, 4, NA))))
expect_equal(length(log$sql), 1L)
expect_equal(length(gregexpr("COUNT(*) AS", log$sql, fixed = TRUE)[[1L]]), 1L)
expect_equal(length(gregexpr(" - COUNT(", log$sql, fixed = TRUE)[[1L]]), 1L)
options(old)
test_con_done(con)
