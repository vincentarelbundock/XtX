library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, matprod = "default", contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))

    ## One shared source, two differently ordered selections, and a
    ## distinct source with the same levels but different membership.
    d <- data.frame(x = 1:6, f = gl(2, 3))
    e <- transform(d, f = rev(f))
    M <- model.matrix(~ x * f, d)
    N <- model.matrix(~ x * f, e)
    key <- rep(1:3, 2)
    w <- c(-2, 0, 1, 3, 1, -1)
    j <- c(4L, 2L, 4L)
    k <- c(1L, 3L)
    for (structured in c(TRUE, FALSE)) {
        options(xtx.structured = structured)
        Z <- design_matrix(~ x * f, e)
        for (X in list(design_matrix(~ x * f, d), design_matrix(M))) {
            expect_identical(crossprod(X[, j], X), base::crossprod(M[, j], M))
            expect_identical(crossprod(X, X[, k]), base::crossprod(M, M[, k]))
            G <- crossprod(X[, j], X[, j] * w)
            expect_identical(G, base::crossprod(M[, j], M[, j] * w))
            expect_identical(G, t(G))
            A <- 2 * (X - Z)
            B <- 3 * (Z - X)
            grouped <- crossprod(A[, j], B[, k], weights = w, by = key, groups = c(3L, 1L))
            for (g in c(3L, 1L)) {
                i <- key == g
                ref <- base::crossprod(2 * (M - N)[i, j], 3 * w[i] * (N - M)[i, k])
                expect_identical(grouped[, , as.character(g)], ref)
            }
        }
    }

    ## An unmatched scale is a third factor. A paired scale or a scale
    ## before a response dot product rounds the entry first. Include a
    ## high-arity term whose requested columns need expansion in R.
    eps <- 2^-27
    z <- c(1 + eps, -1)
    w <- c(1 - eps, 1)
    frame <- as.data.frame(matrix(1, 2L, 33L))
    frame[[1L]] <- z
    form <- as.formula(paste("~", paste(names(frame), collapse = ":")))
    for (X in list(design_matrix(cbind(one = 1, z)), design_matrix(form, frame))) {
        L <- X[, 2L]
        R <- X[, 1L]
        expect_true(within_contract(as.vector(crossprod(w * L, R)), -eps^2, 2, n = 2))
        expect_true(within_contract(as.vector(crossprod(L, R, weights = w)), -eps^2, 2, n = 2))
        expect_true(within_contract(as.vector(crossprod(1 * L, (2 * R) * w)), -2 * eps^2, 4, n = 2))
        expect_identical(as.vector(crossprod(w * L, 1 * R)), 0)
        expect_identical(as.vector(crossprod(w * L, R, weights = c(1, 1))), 0)
        expect_identical(as.vector(crossprod(w * L, matrix(1, 2, 2))), c(0, 0))
    }

    ## Keep each response's missing value, even at an implicit zero.
    ## Cancellation in the other response must still recover one.
    d <- data.frame(f = gl(2, 3))
    X <- design_matrix(~ 0 + f, d)
    M <- model.matrix(~ 0 + f, d)
    Y <- cbind(c(2^100, 1, -2^100, 0, 0, 0), c(NA_real_, rep(0, 5)), c(NaN, rep(0, 5)))
    ref <- base::crossprod(M, Y)
    ref[1L, 1L] <- 1
    expect_identical(crossprod(X, Y), ref)
    expect_identical(is.nan(crossprod(Y, X)), is.nan(base::crossprod(Y, M)))

    options(matprod = "internal")
    expect_identical(crossprod(design_matrix(M), Y), base::crossprod(M, Y))
})

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, matprod = "default")
    on.exit(options(old))
    ## Both products round to the same even mantissa. Moving the scale
    ## outside the projection gives -0.75 instead of the exact zero.
    d <- data.frame(a = rep(1.5 + 2 * 2^-52, 3L), b = rep(1.5 + 3 * 2^-52, 3L))
    M <- model.matrix(~ a + b - 1, d) * .75
    expect_identical(M[, 1L], M[, 2L])
    X <- design_matrix(~ a + b - 1, d) * .75
    b <- c(1, -1) * 2^52
    expect_identical(as.vector(X %*% b), numeric(3L))
    expect_identical(as.vector(X %*% cbind(b, -b)), numeric(6L))
    expect_identical(as.vector(quadratic_diagonal(X, diag(b))), numeric(3L))
})

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))
    products <- function(X, u, w) {
        list(score = crossprod(X, u), gram = crossprod(X, X * w))
    }
    ## Disjoint columns isolate overflow, cancellation, and underflow.
    ## Each last-column pair and triple is half a quantum, which the
    ## product can lose. The exact sum is q.
    q <- 2^-1074
    X <- design_matrix(cbind(c(2, 0, 0, 0, 0, 0), c(0, 1, 1, 1, 0, 0),
                             c(0, 0, 0, 0, .5, .5)))
    u <- c(.5, 2^100, 1, -2^100, q, q)
    w <- c(.Machine$double.xmax, 2^100, 1, -2^100, 2*q, 2*q)
    safe <- replace(w, 1L, .25)
    step <- design_prepare(products, X, rows = c("u", "w"), coefficients = NULL)
    near_gram <- function(G, top, mass) {
        within_contract(unname(G), diag(c(top, 1, q)), diag(c(mass, 2^101, q)), under = diag(c(0, 0, q)))
    }
    near_score <- function(s) within_contract(as.vector(s), c(1, 1, q), c(1, 2^101, q), under = c(0, 0, q))
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        expect_true(near_gram(crossprod(X, X * w), Inf, Inf))
        expect_true(near_score(crossprod(X, u)))
        before <- step(u = u, w = w, outputs = "score")
        expect_true(near_score(before$score))
        for (requested in list("gram", c("score", "gram"), c("gram", "score"))) {
            expect_error(step(u = u, w = w, outputs = requested), "non-finite|overflow")
            expect_true(identical(step(u = u, w = w, outputs = "score"), before, num.eq = FALSE))
        }
        both <- step(u = u, w = safe)
        expect_true(near_gram(both$gram, 1, 1))
        expect_true(identical(both$score, before$score, num.eq = FALSE))
    }
})
