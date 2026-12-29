if (!at_home()) exit_file("at home only")
library(XtX)

standardized <- function(X, g, h = g) {
    M <- design_statistic(X, "mean", by = g)
    S <- design_statistic(X, "sd", by = h)
    (X - g %*% M) / (h %*% S)
}
scaled <- function(X, g) X / (g %*% design_statistic(X, "sd", by = g))
d <- data.frame(x = c(3, 6, 4, 5, 7, 12, 6, 4), z = c(10, 2, 5, 12, 5, 8, 19, 3),
                g = rep(1:2, each = 4), h = rep(1:2, 4))
X <- as.matrix(d[c("x", "z")])
M <- apply(X, 2, function(x) ave(x, d$g, FUN = mean))
S <- apply(X, 2, function(x) ave(x, d$g, FUN = sd))
T <- apply(X, 2, function(x) ave(x, d$h, FUN = sd))
D <- design_matrix(~ 0 + x + z, d)
g <- design_groups(D, d$g)
expect_equal(design_fuse({ crossprod(scaled(D, g)) }), crossprod(X / S))
expect_equal(design_fuse({ crossprod(standardized(D, g)) }), crossprod((X - M) / S))

one <- design_matrix(~ 0 + x, d)
one_group <- design_groups(one, d$g)
expect_equal(design_fuse({ crossprod(scaled(one, one_group)) }), crossprod((X / S)[, 1, drop = FALSE]))

if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
D <- design_matrix(~ 0 + x + z, con, table = "d")
g <- design_groups(D, "g")
h <- design_groups(D, "h")
log <- new.env()
old <- options(xtx.sql_log = log)
plan <- design_fuse({ design_explain(crossprod(standardized(D, g))) })
expect_true(any(plan$operation == "group_standardize" & plan$stage >= 0))
expect_null(log$sql)
for (center in c(TRUE, FALSE)) {
    log$sql <- NULL
    result <- design_fuse({
        W <- if (center) standardized(D, g) else scaled(D, g)
        crossprod(W)
    })
    expect_equal(result, crossprod(if (center) (X - M) / S else X / S))
    expect_equal(length(log$sql), 1L)
    expect_equal(lengths(regmatches(log$sql, gregexpr(" LEFT JOIN ", log$sql, fixed = TRUE))), 1L)
    expect_equal(lengths(regmatches(log$sql, gregexpr(" GROUP BY ", log$sql, fixed = TRUE))), 1L)
}
## A different denominator grouping needs its own reduction.
expect_equal(design_fuse({ crossprod(standardized(D, g, h)) }), crossprod((X - M) / T))
## A second transformation consumes the first set of columns in SQL.
log$sql <- NULL
out <- design_fuse({ crossprod(standardized(standardized(D, g), h)) })
Z <- (X - M) / S
expected <- apply(Z, 2, function(z) ave(z, d$h, FUN = function(v) (v - mean(v)) / sd(v)))
expect_equal(out, crossprod(expected))
expect_equal(length(log$sql), 1L)
options(old)
DBI::dbDisconnect(con)
