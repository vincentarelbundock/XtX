if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))
    frame <- function(Z) {
        d <- data.frame(other = sin(seq_len(nrow(Z))), y = seq_len(nrow(Z)))
        d$Z <- Z
        d
    }
    moments <- function(X, w) {
        list(score = crossprod(X, w), gram = crossprod(X, X * w))
    }
    bind <- function(X) design_prepare(moments, X, coefficients = NULL, rows = "w")
    check <- function(X, M, w) {
        ref <- moments(M, w)
        direct <- moments(X, w)
        expect_identical(colnames(X), colnames(M))
        expect_equal(direct$score, ref$score, tolerance = 1e-11)
        expect_equal(direct$gram, ref$gram, tolerance = 1e-11)
        expect_identical(direct$gram, t(direct$gram))
        step <- bind(X)
        both <- step(w = w)
        expect_equal(both$score, as.vector(ref$score), tolerance = 1e-11)
        expect_equal(both$gram, unname(ref$gram), tolerance = 1e-11)
        expect_identical(both$gram, t(both$gram))
        for (out in list("gram", "score", c("gram", "score"))) {
            expect_identical(step(w = w, outputs = out), both[out])
        }
    }

    ## Formula column names include the term prefix. Keep the matrix
    ## dimensions even when there is only one column.
    set.seed(731)
    n <- 8193L
    Z <- matrix(rnorm(n * 9L), n, dimnames = list(NULL, letters[1:9]))
    w <- runif(n) * rep_len(c(-1, 0, 1), n)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        for (p in c(1L, 9L)) {
            d <- frame(Z[, seq_len(p), drop = FALSE])
            for (form in list(~ 0 + Z, y ~ 0 + Z)) {
                X <- design_matrix(form, d)
                M <- model.matrix(form, d)
                check(X, M, w)
                B <- matrix(sin(seq_len(p * 8L)), p)
                expect_equal(unname(X %*% B), unname(M %*% B), tolerance = 1e-12)
                expect_equal(crossprod(X * w), crossprod(M * w), tolerance = 1e-11)
            }
        }
    }
    ## The same predictor with additional terms needs the complete formula.
    d <- frame(Z[1:31, 1:3])
    u <- w[1:31]
    for (structured in c(TRUE, FALSE)) {
        options(xtx.structured = structured)
        for (form in list(~ 0 + Z, ~ Z, ~ 0 + Z:other, ~ 0 + Z + other)) {
            X <- design_matrix(form, d)
            M <- model.matrix(form, d)
            expect_equal(crossprod(X, u), crossprod(M, u), tolerance = 1e-11)
            expect_equal(crossprod(X, X * u), crossprod(M, M * u), tolerance = 1e-11)
        }
    }
    options(xtx.structured = TRUE, xtx.threads = 1L)

    ## The middle row is the only surviving term, within the error of a
    ## numeric product.
    X <- design_matrix(~ 0 + Z, frame(matrix(1, 3L, 2L)))
    u <- c(1e20, 1, -1e20)
    step <- bind(X)
    for (ans in list(moments(X, u), step(w = u))) {
        expect_true(within_contract(as.vector(ans$score), c(1, 1), 2e20, n = 3))
        expect_true(within_contract(unname(ans$gram), matrix(1, 2L, 2L), 2e20, n = 3))
    }

    ## An owned step keeps its original matrix. Rebinding a modified
    ## design sharing the old cache must see and validate its new values.
    X$vars$Z[2, 1] <- 3
    u <- c(1, 1, -1)
    expect_identical(step(w = u)$score, c(1, 1))
    expect_identical(bind(X)(w = u)$score, c(3, 1))
    expect_identical(as.vector(crossprod(X, u)), c(3, 1))
    X$vars$Z[2, 1] <- 1e308
    expect_error(bind(X))
    for (bad in c(NA_real_, Inf)) {
        X$vars$Z[2, 1] <- bad
        expect_error(bind(X))
        expect_equal(as.vector(crossprod(X, rep(1, 3))), c(bad, 3))
    }

    ## A matrix term can use the dense range even when regrouping would
    ## be unsafe. The small column times a weight is zero: each row can lose
    ## half the least subnormal, times the large column, in the cross term.
    X <- design_matrix(~ 0 + Z, frame(cbind(c(2^240, -2^240), rep(2^-240, 2))))
    u <- c(2^-900, -2^-900)
    for (ans in list(moments(X, u), bind(X)(w = u))) {
        expect_true(within_contract(unname(ans$gram), matrix(c(0, 2^-899, 2^-899, 0), 2L),
                                    matrix(c(2^-419, 2^-899, 2^-899, 0), 2L),
                                    under = 2 * matrix(c(0, 2^(240 - 1075), 2^(240 - 1075), 0), 2L)))
    }

    if (isTRUE(.Machine$longdouble.digits > 53 && .Machine$longdouble.max.exp > 1024)) {
        ## A zero diagonal can conceal cancellation in the off-diagonal.
        Z <- cbind(2^-240 * c(1 - 2^-27, 1), 2^240 * c(1 + 2^-27, -1))
        u <- rep(2^-596, 2L)
        for (X in list(design_matrix(~ 0 + Z, frame(Z)), design_matrix(Z))) {
            for (ans in list(moments(X, u), bind(X)(w = u))) {
                expect_true(within_contract(unname(ans$gram[1, 2]), -2^-650, 2^-595, n = 2))
            }
        }
        X <- design_matrix(~ 0 + Z, frame(matrix(2^-240, 4L, 1L)))
        u <- rep(2^-596, 4L)
        for (ans in list(moments(X, u), bind(X)(w = u))) {
            expect_true(within_contract(as.vector(ans$gram), 2^-1074, 2^-1074, under = 4 / 2 * 2^-1074))
        }
    }

    ## Isolate both logistic tails so an absolute tolerance cannot hide
    ## a zero in the score or on the diagonal.
    logistic <- function(X, b, y) {
        eta <- as.vector(X %*% b)
        p <- plogis(eta)
        q <- plogis(-eta)
        u <- (1 - y) * p - y * q
        w <- p * q
        list(score = crossprod(X, u), gram = crossprod(X, X * w))
    }
    b <- c(-700, -40, 40, 700)
    y <- as.double(b > 0)
    X <- design_matrix(~ 0 + Z, frame(diag(4)))
    step <- design_prepare(logistic, X, fixed = list(y = y))
    tail <- exp(-abs(b))
    for (ans in list(logistic(X, b, y), step(b = b))) {
        expect_equal(as.vector(ans$score) / tail, (1 - 2 * y) / (1 + tail), tolerance = 1e-12)
        expect_equal(unname(diag(ans$gram)) / tail, 1 / (1 + tail)^2, tolerance = 1e-12)
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 8193L
    Z <- matrix(1, n, 13L)
    Z[, 13L] <- 0
    d <- data.frame(row = seq_len(n))
    d$Z <- Z
    Y <- matrix(0, n, 3L)
    Y[1:3, 1] <- c(1e20, 1, -1e20)
    Y[n, 2] <- 3
    expected <- cbind(rep(1, 13), 3, 0)
    expected[13L, ] <- 0
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        for (X in list(design_matrix(~ 0 + Z, d), design_matrix(Z))) {
            mass <- cbind(2e20 * (expected[, 1L] != 0), 0, 0)
            expect_true(within_contract(unname(crossprod(X, Y)), expected, mass))
            Y[n, 3] <- NA_real_
            expect_identical(unname(crossprod(X, Y)[, 3]), rep(NA_real_, 13))
            Y[n, 3] <- 0
        }
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 131075L
    Z <- matrix(1, n, 2L)
    Z[c(1L, n), 2L] <- 1 + 2^-27
    d <- data.frame(row = seq_len(n))
    d$Z <- Z
    scores <- function(X, u, v) list(s = crossprod(X, u), t = crossprod(X, v))
    u <- v <- numeric(n)
    ## Opposite products span workers and the last partial vector.
    u[c(1L, 2L, n)] <- c(1e40, 1, -1e40)
    v[c(1L, 5L, n)] <- c(2^26, 2^-30, -2^26)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        for (X in list(design_matrix(~ 0 + Z, d), design_matrix(Z))) {
            step <- design_prepare(scores, X, coefficients = NULL, rows = c("u", "v"))
            both <- step(u = u, v = v)
            near <- function(got, want, r) within_contract(got, want, colSums(abs(Z * r)), n = n)
            expect_true(near(both$s, c(1, 1), u))
            expect_true(near(both$t, rep(2^-30, 2L), v))
            for (out in c("s", "t")) expect_identical(step(u = u, v = v, outputs = out), both[out])
            expect_true(near(as.vector(crossprod(X, u)), c(1, 1), u))
            expect_true(near(as.vector(crossprod(X, v)), rep(2^-30, 2L), v))
            if (isTRUE(.Machine$longdouble.digits > 53)) {
                w <- numeric(n)
                w[1:2] <- c(1 - 2^-27, -1)
                expect_true(near(as.vector(crossprod(X, w)), c(-2^-27, -2^-54), w))
            }
        }
    }
})
