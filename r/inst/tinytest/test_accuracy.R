if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, Z, u) {
        list(g = crossprod(X, u), xz = crossprod(X, Z * u), zx = crossprod(Z, X * u))
    }
    bind <- design_compile(products, designs = c("X", "Z"), rows = "u", coefficients = NULL)
    for (n in c(6L, 131072L)) {
        design <- list(X = design_matrix(~ 0 + f, data.frame(f = gl(2, n / 2))),
                       Z = matrix(1, n, 1))
        step <- bind(design)
        same_design <- design_prepare(function(X, u) list(g = crossprod(X, u), H = crossprod(X, X * u)),
                                      design$X, rows = "u", coefficients = NULL)
        grouped <- bind(design, by = rep(1:2, each = n / 2))
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            for (large in c(1e16, 1e20)) {
                u <- numeric(n)
                u[c(1, 2, n / 2, n)] <- c(large, 1, -large, -3)
                want <- c(1, -3)
                X <- design$X
                expect_identical(as.numeric(crossprod(X, u)), want)
                if (n == 6L) {
                    W <- matrix(u, n, 129L)
                    W[, 129L] <- -u
                    expect_identical(unname(crossprod(X, W)), outer(want, c(rep(1, 128), -1)))
                }
                expect_identical(unname(crossprod(X, X * u)), diag(want))
                z <- same_design(u = u)
                expect_identical(as.numeric(z$g), want)
                expect_identical(unname(z$H), diag(want))
                for (keys in list("g", "xz", "zx", c("g", "xz", "zx"), c("zx", "g", "xz"))) {
                    got <- step(u = u, outputs = keys)
                    expect_identical(names(got), keys)
                    for (key in keys)
                        expect_identical(as.numeric(got[[key]]), want)
                }
                direct <- design_statistic(X, "sum", by = rep(1:2, each = n / 2), weights = u)
                expect_identical(unname(direct), diag(want))
                by_group <- grouped(u = u)
                for (key in c("g", "xz", "zx"))
                    expect_identical(as.numeric(by_group[[key]]), c(1, 0, 0, -3))
            }
        }
    }
})

## The sums by level stay exact beside numeric columns, whose sums have the
## error of BLAS, across workers and a partial final tile. The intercept is
## one of the numeric columns with several responses.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 65539L
    h <- 2^-27
    x <- rep(1, n)
    x[1L] <- 1 + h
    D <- design_matrix(~ x + f, data.frame(x, f = factor(seq_len(n) %% 3L)))
    Y <- matrix(0, n, 2L)
    Y[c(1L, n), 1L] <- c(1 - h, -1)
    Y[c(2L, 3L, n), 2L] <- c(1e20, 1, -1e20)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        result <- unname(crossprod(D, Y))
        for (j in 1:2) {
            single <- as.vector(crossprod(D, Y[, j]))
            expect_identical(result[3:4, j], single[3:4])
            expect_identical(single[1L], c(-h, 1)[j])
            want <- cbind(c(-h, -h * h), 1)[, j]
            for (got in list(result[1:2, j], single[1:2]))
                expect_true(within_contract(got, want, sum(abs(x * Y[, j])), n = n, largest = 1e20))
        }
    }
})

## The same row can be a prediction or part of a larger expression.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    score <- function(X, b) {
        z <- drop(X %*% b)
        list(value = sum(z), positive = sum(1 * (0 < z)))
    }
    n <- 8195L
    d <- data.frame(x = rep(1, n), f = factor(rep(c("a", "b"), length.out = n)))
    D <- design_matrix(~ x + f, d)
    M <- matrix(1, n, 3L)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        for (X in list(design_matrix(M), design_matrix(~ 0 + M, list(M = M)), D)) {
            b <- c(2^60, 1, -2^60)
            want <- if (identical(X, D)) ifelse(d$f == "b", 1, 2^60) else rep(1, n)
            mass <- drop(abs(as.matrix(X)) %*% abs(b))
            expect_true(within_contract(as.numeric(X %*% b), want, unname(mass), 3))
            step <- design_prepare(score, X)
            z <- step(b = b)
            expect_true(within_contract(z$value, sum(want), sum(mass), 3, n, max(mass)))
            ## Only a row without cancellation has a sign for certain.
            expect_true(z$positive >= sum(want > 1))
            expect_identical(step(b = b, outputs = "positive")$positive, z$positive)
        }
        X <- design_matrix(matrix(1, 1L, 3L))
        b <- c(2^60, 1, -2^60)
        expect_true(within_contract(design_prepare(score, X)(b = b)$value, 1, 2^61, 3))
        A <- design_matrix(matrix(1, 1L, 4L))
        expect_true(within_contract(as.numeric(A %*% c(b, 4096)), 4097, 2^61, 4))
        expect_true(within_contract(design_prepare(score, A)(b = c(b, 4096))$value, 4097, 2^61, 4))
        bad <- matrix(c(1, NA_real_), 1L)
        expect_identical(design_matrix(bad) %*% c(0, 0), bad %*% c(0, 0))
        if (isTRUE(.Machine$longdouble.max.exp > .Machine$double.max.exp)) {
            top <- .Machine$double.xmax
            expect_identical(as.numeric(X %*% c(top, top, -top)), top)
            ## Each product can lose half of the least subnormal.
            got <- as.numeric(design_matrix(matrix(.5, 1L, 2L)) %*% rep(2^-1074, 2L))
            expect_true(within_contract(got, 2^-1074, 2^-1074, 2, under = 2^-1074))
        }
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    score <- function(X, w) list(g = crossprod(X, w), s = sum(w))
    check <- function(x, w, want) {
        for (X in list(design_matrix(matrix(x)), design_matrix(~ 0 + x, data.frame(x)))) {
            near <- function(got) within_contract(as.numeric(got), want, sum(abs(x * w)), n = length(x),
                                                  under = length(x) / 2 * 2^-1074)
            expect_true(near(crossprod(X, w)))
            step <- design_prepare(score, X, coefficients = NULL, rows = "w")
            g <- step(w = w, outputs = "g")$g
            expect_true(near(g))
            expect_identical(step(w = w, outputs = c("s", "g"))$g, g)
        }
    }
    ## The leading product rounds to one. Its residual, which is the
    ## entire answer, is within the error of a sum of these products.
    d <- 2^-27
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        check(c(1 + d, 1), c(1 - d, -1), -d * d)
        check(c(.5, .5), rep(2^-1074, 2L), 2^-1074)
        check(rep(1, 3L), c(2^100, 15, -2^100), 15)
    }
})
