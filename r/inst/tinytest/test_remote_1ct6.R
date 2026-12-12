## design_moments() of a remote design takes names of columns and DBI::SQL() expressions, as
## crossprod() does (Kata 1ct6); in memory a name is a clear error; design_finite() of a remote
## design is a clear error (not an assertion on `x`).
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
library(XtX)
source("helpers.R")

con <- test_con()
set.seed(3)
d <- data.frame(y = rnorm(80), x = rnorm(80), f = gl(4, 20), w = runif(80))
DBI::dbWriteTable(con, "d", d)
D <- design_matrix(y ~ x + f, con, table = "d")
M <- design_matrix(y ~ x + f, d)
same <- function(a, b) isTRUE(all.equal(as.vector(unlist(a)), as.vector(unlist(b)), tolerance = 1e-10))
moms <- function(m) lapply(m[c("xtx", "xty", "yty", "tss")], as.vector)

ref <- design_moments(M, d$y, d$w)
for (args in list(list("y", "w"), list(DBI::SQL("y"), DBI::SQL("w")), list("y", with(D, w)),
                  list(with(D, y), "w"))) {
    m <- do.call(design_moments, c(list(D), args))
    expect_true(same(moms(m), moms(ref)))
    expect_true(same(m$xty, crossprod("w" * D, "y")))
}
expect_true(same(moms(design_moments(D, "y")), moms(design_moments(M, d$y))))
expect_true(same(design_moments(D, DBI::SQL("2 * y"))$xty, 2 * crossprod(D, "y")))
expect_true(same(design_moments(D, "y", centered = FALSE)$xty, crossprod(D, "y")))
## scaled, column subset, filtered
expect_true(same(design_moments(2 * D, "y")$xty, 2 * crossprod(D, "y")))
expect_true(same(design_moments(D[, 1:2], "y")$xty, crossprod(D, "y")[1:2, ]))
Df <- D[DBI::SQL("x > 0"), ]
expect_true(same(moms(design_moments(Df, "y", "w")), moms(design_moments(M[d$x > 0, ], d$y[d$x > 0], d$w[d$x > 0]))))
## errors
expect_error(design_moments(D, c("y", "x")), "z")
expect_error(design_moments(D, "y", c("w", "x")), "w")
expect_error(design_moments(D, "nope"), "no column `nope`")
expect_error(design_moments(M, "y"), "column names are for remote designs")
expect_error(design_moments(M, d$y, "w"), "column names are for remote designs")

for (X in list(D, 2 * D, D[, 1:2], Df))
    expect_error(design_finite(X), "not available for a remote design")
