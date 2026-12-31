if (!at_home()) exit_file("at home only: not run on CRAN")
if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", mtcars)
D <- design_matrix(~ wt + am, con, table = "cars")
g <- design_groups(D, "cyl", lazy = TRUE)
h <- design_groups(D, "gear", lazy = TRUE)
sweeps <- function(z, groups) {
    for (k in groups) z <- z - k %*% design_statistic(z, "mean", by = k)
    z
}
log <- new.env()
op <- options(xtx.sql_log = log)
## An intermediate still in use and the number of groups must survive
## the projections between sweeps.
out <- local({
    first <- D - g %*% design_statistic(D, "mean", by = g)
    second <- first - h %*% design_statistic(first, "mean", by = h)
    third <- second - g %*% design_statistic(second, "mean", by = g)
    last <- third - h %*% design_statistic(third, "mean", by = h)
    list(gram = crossprod(last, first), groups = g$G)
})
expect_identical(length(log$sql), 1L)
expect_true(any(grepl("EXCLUDE (", log$sql, fixed = TRUE)))
expect_identical(out$groups, 3L)
a <- sweeps(D, list(g))
b <- sweeps(a, list(h, g, h))
expect_equal(out$gram, crossprod(b, a), tolerance = 1e-9)

log$sql <- NULL
out <- local({
    means <- design_statistic(D, "mean", by = g)
    crossprod(g %*% means, g %*% means)
})
expect_identical(length(log$sql), 1L)
expect_identical(length(strsplit(log$sql[1L], "LEFT JOIN", fixed = TRUE)[[1L]]), 2L)
m <- g %*% design_statistic(D, "mean", by = g)
expect_equal(out, crossprod(m, m))
## A narrow prediction with a factor lookup benefits from a shared
## input only when it also appears outside its grouped reduction.
DBI::dbExecute(con, paste("CREATE TABLE d AS SELECT i % 9 AS g, (i % 50)::VARCHAR AS f,",
                          "sin(i) AS x FROM range(500) t(i)"))
D <- design_matrix(~ 0 + f + x, con, table = "d")
g <- design_groups(D, "g", lazy = TRUE)
beta <- seq_len(ncol(D))
log$sql <- NULL
out <- local({
    p <- D %*% beta
    m <- g %*% design_statistic(p, "mean", by = g)
    list(gram = crossprod(p - m, p), groups = g$G)
})
expect_identical(length(log$sql), 1L)
expect_true(grepl("WITH ", log$sql[1L], fixed = TRUE))
expect_identical(length(strsplit(log$sql[1L], "LEFT JOIN", fixed = TRUE)[[1L]]), 3L)
expect_identical(out$groups, 9L)
log$sql <- NULL
other <- local({
    p <- D %*% beta
    m <- g %*% design_statistic(p, "mean", by = g)
    crossprod(m)
})
expect_false(grepl("WITH ", log$sql[1L], fixed = TRUE))
p <- D %*% beta
m <- g %*% design_statistic(p, "mean", by = g)
expect_equal(out$gram, crossprod(p - m, p))
expect_equal(other, crossprod(m))
options(op)
DBI::dbDisconnect(con)
