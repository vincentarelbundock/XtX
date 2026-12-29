## Intermediate products of a scale, a weight and a design column can be
## out of range even when the requested product is ordinary.
if (!at_home() || !requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("requires DuckDB at home")
}
library(XtX)
source("helpers.R")
con <- test_con()

DBI::dbWriteTable(con, "wide", data.frame(x = rep(1e200, 2), z = 1e-200, w = 1e-200))
DBI::dbWriteTable(con, "large", data.frame(z = rep(0.01, 3), x = 1.5, w = 4.3e307))
old <- options("xtx.remote_compress")
for (mode in c(FALSE, TRUE)) {
    options(xtx.remote_compress = mode)
    X <- design_matrix(~ 0 + x, con, table = "wide")
    Z <- design_matrix(~ 0 + z, con, table = "wide")
    expect_equal(as.numeric(crossprod("z" * X)), 2)
    expect_equal(as.numeric(crossprod("x" * Z)), 2)
    expect_equal(as.numeric(crossprod("z" * X, weights = "w")) / 1e-200, 2)
    expect_identical(crossprod("z" * X, weights = "w"), crossprod("z" * X, "w" * ("z" * X)))
    expect_identical(crossprod("z" * X, weights = "w"), crossprod("w" * ("z" * X), "z" * X))
    expect_equal(as.numeric(gram_diagonal("z" * X)), 2)
    expect_equal(as.numeric(gram_diagonal("x" * Z)), 2)
    expect_equal(as.numeric(gram_diagonal(X, weights = "w")) / 1e200, 2)
    expect_equal(as.numeric(gram_diagonal("z" * X, weights = "w")) / 1e-200, 2)
    expect_equal(as.numeric(crossprod("z" * X, "w")) / 1e-200, 2)
    D <- design_matrix(~ 0 + x + z, con, table = "wide")
    G <- crossprod(D, "w" * D)
    expect_identical(G, t(G))
    expect_equal(G[1, 2] / 1e-200, 2)
    D <- design_matrix(~ 0 + z + x, con, table = "large")
    G <- crossprod(D, "w" * D)
    expect_identical(G, t(G))
    expect_equal(G[1, 2] / 1e306, 1.935)
}
options(old)

## On scoring with na.pass, only the columns using the missing part
## of a matrix variable are missing, including within groups.
fn <- function(x) cbind(x, suppressWarnings(log(x)))
d <- data.frame(x = 1:4, g = c(1, 1, 2, 2), f = c("a", "b", "a", "b"))
score <- d
score$x[2L] <- -1L
DBI::dbWriteTable(con, "score", score)
for (fo in list(~ fn(x), ~ fn(x) * f, ~ f:fn(x))) {
    M <- design_matrix(fo, d)
    D <- suppressMessages(design_matrix(M, con, table = "score"))
    X <- as.matrix(design_matrix(M, score))
    expect_equal(crossprod(D), crossprod(X))
    expect_equal(colSums(D), colSums(X))
    expect_equal(gram_diagonal(D), diag(crossprod(X)))
    expect_equal(unname(crossprod(D, "g")), unname(crossprod(X, score$g)))
    expect_equal(design_statistic(D, "sum", by = "g"), rowsum(X, score$g))
}
test_con_done(con)
