## The fused in-memory kernels (src/fused.c) give exactly what the R
## expressions they replace give. (Those of the fits: xtx.fit, test_kernels.R.)
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
ns <- asNamespace("XtX")
cl <- function(nm) get(paste0("C_", nm), ns)

set.seed(11)
n <- 500L
z <- rnorm(n)
z[c(3, 9)] <- c(NA, NaN)
w <- runif(n)
w[c(5, 7)] <- c(0, NA)

## xtx_c_ifelse() (a missing test gives NA) and xtx_c_present() (a missing value
## gives FALSE, never NA)
test <- z > 0
r_ifelse <- function(test, yes, no) {
    out <- rep_len(as.double(no), length(test))
    i <- which(test)
    out[i] <- if (length(yes) == 1L) yes else yes[i]
    out[is.na(test)] <- NA
    out
}
expect_identical(ns$xtx_c_ifelse(test, w, 0), r_ifelse(test, w, 0))
expect_identical(ns$xtx_c_ifelse(test, 2L, w), r_ifelse(test, 2L, w))
expect_identical(ns$xtx_c_present(z), !is.na(z))
expect_identical(ns$xtx_c_present(c(1, NA, NaN, Inf, -Inf)), c(TRUE, FALSE, FALSE, TRUE, TRUE))
expect_identical(ns$xtx_c_present(c(1L, NA)), c(TRUE, FALSE))
expect_identical(ns$xtx_c_present(c(TRUE, NA)), c(TRUE, FALSE))
expect_identical(ns$xtx_c_present(matrix(c(1, NaN), 1L)), matrix(c(TRUE, FALSE), 1L))

G <- c(7L, 4L)
codes <- list(sample.int(7L, n, TRUE), sample.int(4L, n, TRUE))
zz <- rnorm(n)

## codes are checked before a kernel indexes by them (out of 1..G, NA)
for (bad in list(c(codes[[1L]][-1L], 8L), c(codes[[1L]][-1L], 0L), c(codes[[1L]][-1L], NA))) {
    expect_error(.Call(cl("xtx_fe_gsum"), bad, 7L, zz, 1L), "outside 1..G")
    expect_error(.Call(cl("xtx_fe_crosstabs"), bad, list(codes[[2L]]), NULL, 7L, 4L, 1L), "outside 1..G")
    expect_error(.Call(cl("xtx_fe_crosstabs"), codes[[2L]], list(bad), NULL, 4L, 7L, 1L), "outside 1..G")
    expect_error(.Call(cl("xtx_fe_nested"), codes[[2L]], bad, 7L), "outside 1..G")
}
expect_error(.Call(cl("xtx_fe_gsum"), codes[[1L]] + 0, 7L, zz, 1L), "integer")

## unused factor levels, and ALTREP variables copied once
f <- factor(c("a", "b", NA), levels = c("a", "b", "c"))
expect_true(.Call(cl("xtx_levels_unused"), f, 3L))
expect_false(.Call(cl("xtx_levels_unused"), droplevels(f), 2L))
vars <- list(a = 1:10, b = structure(c(1L, 2L), levels = c("x", "y"), class = "factor"))
u <- .Call(cl("xtx_unwrap_vars"), vars, NULL, NULL)[[1L]]
expect_identical(u, vars)

## Materialized columns can be shared. A whole matrix stays borrowed
## until binding. Pointer equality is checked per variable.
local({
    raw <- list(x = 1:1000, y = rep(1, 1000), Z = matrix(1, 1000, 2L))
    storage <- .Call(cl("xtx_unwrap_vars"), raw, NULL, NULL)
    expect_identical(storage[[1L]], raw)
    expect_identical(storage[[2L]][[1L]], raw$x)
    expect_identical(storage[[2L]][[2L]], raw$y)
    expect_null(storage[[2L]][[3L]])
    expect_true(storage[[3L]])
    bound <- .Call(cl("xtx_unwrap_vars"), storage[[1L]], storage[[2L]], list())
    expect_identical(unname(bound[[1L]]), bound[[2L]])
    changed <- storage[[1L]]
    changed$x <- rep(2L, 1000)
    next_storage <- .Call(cl("xtx_unwrap_vars"), changed, storage[[2L]], NULL)
    expect_identical(next_storage[[2L]][[1L]], changed$x)
    expect_false(bound[[3L]])
})

## Changing a data frame in place must not invalidate an earlier verdict.
if (requireNamespace("data.table", quietly = TRUE)) local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    total <- function(X, b) list(value = sum(drop(X %*% b)))
    d <- data.frame(x = c(1, 2, 3, 4), f = factor(c("a", "b", "a", "b")))
    for (source in list(d, data.table::as.data.table(d))) {
        D <- design_matrix(~ x * f, source)
        M <- as.matrix(D)
        expect_true(design_finite(D))
        before <- design_prepare(total, D)
        data.table::set(source, i = 1L, j = "x", value = NaN)
        expect_true(is.nan(source$x[1]))
        expect_identical(as.matrix(D), M)
        expect_true(design_finite(D))
        expect_equal(crossprod(D), crossprod(M))
        b <- rep(1, ncol(D))
        expect_identical(before(b = b), design_prepare(total, D)(b = b))
        expect_identical(before(b = b)$value, sum(M))
    }
})

## Replacing a variable in a copy cannot carry across its old verdict.
local({
    D <- design_matrix(~ x, data.frame(x = c(1, 2, 3)))
    expect_true(design_finite(D))
    changed <- D
    changed$vars$x[1L] <- Inf
    expect_false(design_finite(changed))
    expect_true(design_finite(D))
})
