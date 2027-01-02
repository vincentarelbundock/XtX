if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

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

## Only column two needs a wide retry. Column one retains the rounding
## residual of (1+h)*(1-h), even across workers and a partial final tile.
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
        for (j in 1:2) expect_identical(result[, j], as.vector(crossprod(D, Y[, j])))
        expect_identical(result[2L, 2L], 1)
        if (isTRUE(.Machine$longdouble.digits > 53)) expect_identical(result[2L, 1L], -h * h)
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
            expect_identical(as.numeric(X %*% b), want)
            step <- design_prepare(score, X)
            expect_identical(step(b = b, outputs = "positive")$positive, as.double(n))
            expect_identical(step(b = b)$positive, as.double(n))
        }
        X <- design_matrix(matrix(1, 1L, 3L))
        b <- c(2^60, 1, -2^60)
        expect_identical(design_prepare(score, X)(b = b)$value, 1)
        ## A nonzero residual can also be missing a whole unit.
        A <- design_matrix(matrix(1, 1L, 4L))
        expect_identical(as.numeric(A %*% c(b, 4096)), 4097)
        expect_identical(design_prepare(score, A)(b = c(b, 4096))$value, 4097)
        bad <- matrix(c(1, NA_real_), 1L)
        expect_identical(design_matrix(bad) %*% c(0, 0), bad %*% c(0, 0))
        if (isTRUE(.Machine$longdouble.max.exp > .Machine$double.max.exp)) {
            top <- .Machine$double.xmax
            expect_identical(as.numeric(X %*% c(top, top, -top)), top)
            expect_identical(as.numeric(design_matrix(matrix(.5, 1L, 2L)) %*% rep(2^-1074, 2L)), 2^-1074)
        }
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    score <- function(X, w) list(g = crossprod(X, w), s = sum(w))
    check <- function(x, w, want) {
        for (X in list(design_matrix(matrix(x)), design_matrix(~ 0 + x, data.frame(x)))) {
            expect_identical(as.numeric(crossprod(X, w)), want)
            step <- design_prepare(score, X, coefficients = NULL, rows = "w")
            for (outputs in list("g", c("s", "g"))) {
                expect_identical(as.numeric(step(w = w, outputs = outputs)$g), want)
            }
        }
    }
    ## The leading product rounds to one. After cancellation its
    ## residual is the entire answer.
    d <- 2^-27
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        check(c(1 + d, 1), c(1 - d, -1), -d * d)
        check(c(.5, .5), rep(2^-1074, 2L), 2^-1074)
        check(rep(1, 3L), c(2^100, 15, -2^100), 15)
    }
})
