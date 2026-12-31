if (!at_home()) exit_file("at home only")
library(XtX)

standardized_gram <- function(X, g, h = g) {
    design_fuse({
        m <- design_statistic(X, "mean", by = g)
        s <- design_statistic(X, "sd", by = h)
        crossprod((X - g %*% m) / (h %*% s))
    })
}
scaled_gram <- function(X, g) {
    design_fuse({ crossprod(X / (g %*% design_statistic(X, "sd", by = g))) })
}
d <- data.frame(x = c(3, 6, 4, 5, 7, 12, 6, 4), z = c(10, 2, 5, 12, 5, 8, 19, 3),
                g = rep(1:2, each = 4), h = rep(1:2, 4))
X <- as.matrix(d[c("x", "z")])
M <- apply(X, 2, function(x) ave(x, d$g, FUN = mean))
S <- apply(X, 2, function(x) ave(x, d$g, FUN = sd))
T <- apply(X, 2, function(x) ave(x, d$h, FUN = sd))
D <- design_matrix(~ 0 + x + z, d)
g <- design_groups(D, d$g)
expect_equal(scaled_gram(D, g), crossprod(X / S))
expect_equal(standardized_gram(D, g), crossprod((X - M) / S))

one <- design_matrix(~ 0 + x, d)
one_group <- design_groups(one, d$g)
expect_equal(scaled_gram(one, one_group), crossprod((X / S)[, 1, drop = FALSE]))

if (!requireNamespace("duckdb", quietly = TRUE)) exit_file("needs duckdb")
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "d", d)
D <- design_matrix(~ 0 + x + z, con, table = "d")
g <- design_groups(D, "g")
h <- design_groups(D, "h")
log <- new.env()
old <- options(xtx.sql_log = log)
plan <- design_fuse({
    m <- design_statistic(D, "mean", by = g)
    s <- design_statistic(D, "sd", by = g)
    design_explain(crossprod((D - g %*% m) / (g %*% s)))
})
expect_true(any(plan$operation == "group_standardize" & plan$stage >= 0))
expect_null(log$sql)
for (center in c(TRUE, FALSE)) {
    log$sql <- NULL
    result <- if (center) standardized_gram(D, g) else scaled_gram(D, g)
    expect_equal(result, crossprod(if (center) (X - M) / S else X / S))
    expect_equal(length(log$sql), 1L)
    expect_equal(lengths(regmatches(log$sql, gregexpr(" LEFT JOIN ", log$sql, fixed = TRUE))), 1L)
    expect_equal(lengths(regmatches(log$sql, gregexpr(" GROUP BY ", log$sql, fixed = TRUE))), 1L)
}
## A different denominator grouping needs its own reduction.
expect_equal(standardized_gram(D, g, h), crossprod((X - M) / T))
## A second transformation consumes the first set of columns in SQL.
log$sql <- NULL
out <- design_fuse({
    m <- design_statistic(D, "mean", by = g)
    s <- design_statistic(D, "sd", by = g)
    z <- (D - g %*% m) / (g %*% s)
    m2 <- design_statistic(z, "mean", by = h)
    s2 <- design_statistic(z, "sd", by = h)
    crossprod((z - h %*% m2) / (h %*% s2))
})
Z <- (X - M) / S
expected <- apply(Z, 2, function(z) ave(z, d$h, FUN = function(v) (v - mean(v)) / sd(v)))
expect_equal(out, crossprod(expected))
expect_equal(length(log$sql), 1L)
options(old)
DBI::dbDisconnect(con)
