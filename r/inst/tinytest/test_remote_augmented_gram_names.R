## augmented_gram() of a remote design takes names of columns and DBI::SQL() expressions, as
## crossprod() does (Kata 1ct6); in memory a name is a clear error; design_finite() of a remote
## design is a clear error (not an assertion on `x`).
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE)) {
    exit_file("duckdb is not installed")
}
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

ref <- XtX:::xtx_augmented_gram(M, d$y, d$w)
for (args in list(list("y", "w"), list(DBI::SQL("y"), DBI::SQL("w")), list("y", with(D, w)), list(with(D, y), "w"))) {
    m <- do.call(XtX:::xtx_augmented_gram, c(list(D), args))
    expect_true(same(moms(m), moms(ref)))
    expect_true(same(m$xty, crossprod("w" * D, "y")))
}
expect_true(same(moms(XtX:::xtx_augmented_gram(D, "y")), moms(XtX:::xtx_augmented_gram(M, d$y))))
expect_true(same(XtX:::xtx_augmented_gram(D, DBI::SQL("2 * y"))$xty, 2 * crossprod(D, "y")))
expect_true(same(XtX:::xtx_augmented_gram(D, "y", centered = FALSE)$xty, crossprod(D, "y")))
## scaled, column subset, filtered
expect_true(same(XtX:::xtx_augmented_gram(2 * D, "y")$xty, 2 * crossprod(D, "y")))
expect_true(same(XtX:::xtx_augmented_gram(D[, 1:2], "y")$xty, crossprod(D, "y")[1:2, ]))
Df <- D[DBI::SQL("x > 0"), ]
expect_true(same(moms(XtX:::xtx_augmented_gram(Df, "y", "w")), moms(XtX:::xtx_augmented_gram(M[d$x > 0, ], d$y[d$x > 0], d$w[d$x > 0]))))
## errors
expect_error(XtX:::xtx_augmented_gram(D, c("y", "x")), "z")
expect_error(XtX:::xtx_augmented_gram(D, "y", c("w", "x")), "weights")
expect_error(XtX:::xtx_augmented_gram(D, "nope"), "no column `nope`")
expect_error(XtX:::xtx_augmented_gram(M, "y"), "column names are for remote designs")
expect_error(XtX:::xtx_augmented_gram(M, d$y, "w"), "`z` and `weights` are numeric vectors")
## (the weights are `weights`, as in Python; xtx#yxcr)
expect_identical(names(formals(XtX:::xtx_augmented_gram)), c("x", "z", "weights", "centered"))
expect_identical(XtX:::xtx_augmented_gram(M, d$y, weights = d$w), ref)
## no `n` argument (xtx#yxcr): the mean of z is over the rows of the design, also where R computes the moments
## of z, not the kernel: a z with names, a dim or a class in memory, a scaled remote design (filtered: fewer rows)
tss <- function(y) sum((y - mean(y))^2)
z50 <- d$y + 50
for (z in list(setNames(z50, seq_along(z50)), matrix(z50, ncol = 1L), structure(z50, class = "xtx_test_num"))) {
    expect_equal(XtX:::xtx_augmented_gram(M, z)$tss, tss(z50), tolerance = 1e-12)
}
for (X in list(2 * D, (2 * D)[, 1:2])) {
    expect_equal(XtX:::xtx_augmented_gram(X, DBI::SQL("y + 50"))$tss, tss(z50), tolerance = 1e-12)
}
expect_equal(XtX:::xtx_augmented_gram(2 * Df, DBI::SQL("y + 50"))$tss, tss(z50[d$x > 0]), tolerance = 1e-12)

for (X in list(D, 2 * D, D[, 1:2], Df)) {
    expect_error(design_finite(X), "not available for a remote design")
}

# Explicit product names apply the weights only to their own SQL sums.
keys <- c("xtx", "xty", "yty", "xtwx", "xtwy", "ytwy", "diag_xtx", "diag_xtwx",
          "xb", "eta", "diag_xvxt")
for (A in list(D, 2 * D, D[, 2:3], (2 * D)[, 2:3])) {
    b <- seq_len(ncol(A))
    V <- diag(ncol(A))
    ref <- design_products(as.matrix(A), b, y = as.matrix(d[c("y", "x")]), w = d$w,
                           V = V, offset = d$x, outputs = keys)
    z <- design_products(A, b, y = c("y", "x"), w = "w", V = V, offset = "x", outputs = keys)
    expect_identical(names(z), keys)
    for (key in keys) expect_true(same(as.vector(z[[key]]), ref[[key]]), info = key)
    expect_true(same(design_products(A, w = "w", outputs = "diag_xtwx")$diag_xtwx, ref$diag_xtwx))
    expect_true(same(design_products(A, y = DBI::SQL("2*y"), w = with(D, w),
                                     outputs = "xtwy")$xtwy, 2 * ref$xtwy[, 1L]))
}
expect_error(design_products(D, numeric(ncol(D)), row_kernel("gaussian", d$y), outputs = "value"),
             "design_reduce")
expect_error(design_products(D, y = "nope", outputs = "xty"), "no column")
expect_error(design_products(D, w = c("w", "y"), outputs = "xtwx"))
expect_true(same(design_products(D, y = c("y", "x"), outputs = "yty")$yty, crossprod(as.matrix(d[c("y", "x")]))))
expect_true(same(design_products(D, y = "y", w = "w", outputs = "ytwy")$ytwy, sum(d$w * d$y^2)))
miss <- design_products(D, y = DBI::SQL("CASE WHEN x > 0 THEN NULL ELSE y END"), outputs = "yty")
expect_true(is.na(miss$yty[1L, 1L]))
