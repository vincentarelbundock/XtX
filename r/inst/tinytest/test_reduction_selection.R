if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

## Output selection must preserve the arithmetic at a fixed thread budget.
## The dense reference uses a separate reduction order, so only that
## comparison has a tolerance. Leave a partial tile after four workers.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    i <- seq_len(32779L)
    d <- data.frame(x = sin(i / 37) + i / 1e5, f = factor(i %% 3L))
    M <- model.matrix(~ x * f, d)
    Z <- cbind(cos(i / 51), sin(i / 23) - 0.2)
    w <- cos(i / 29) - 0.1
    b <- seq(-0.4, 0.3, length.out = ncol(M))

    check <- function(run, ref) {
        ref$score <- as.vector(ref$score)
        keys <- names(ref)
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            all <- run(NULL)
            expect_identical(names(all), keys)
            expect_identical(all$gram, t(all$gram))
            for (key in keys) {
                x <- all[[key]]
                target <- ref[[key]]
                expect_identical(dim(x), dim(target))
                expect_identical(length(x), length(target))
                expect_true(max(abs(x - target) / (1 + abs(target))) < 1e-10)
                expect_identical(run(key), all[key], info = paste(key, threads))
            }
            for (out in list(rev(keys), c("score", "total"), c("gram", "score"))) {
                expect_identical(run(out), all[out], info = paste(c(threads, out), collapse = " "))
            }
        }
    }

    ## One shared input. Asking only for the score or the Gram can
    ## otherwise turn a joint reduction into a different primitive.
    sums <- function(X, w) {
        list(total = sum(w), score = crossprod(X, w), gram = crossprod(X, X * w),
             plain = crossprod(X))
    }
    ## A rectangular output reads the same signed weights as the Gram.
    ## Selecting it introduces a second design into the live row program.
    products <- function(X, Z, b, w) {
        eta <- drop(X %*% b)
        u <- eta + w
        list(total = sum(u * u), score = crossprod(X, u), gram = crossprod(X, X * u),
             xz = crossprod(X, Z * u), zx = crossprod(Z, X * u))
    }
    bind <- design_compile(products, designs = c("X", "Z"), fixed = "w")
    for (X in list(M, design_matrix(~ x * f, d))) {
        step <- design_prepare(sums, X, fixed = list(w = w), coefficients = NULL)
        check(function(out) step(outputs = out), sums(M, w))
        mixed <- bind(list(X = X, Z = Z), fixed = list(w = w))
        check(function(out) mixed(b = b, outputs = out), products(M, Z, b, w))
    }
})

## Cancellation leaves each numeric sum within its bound, and a sum of
## weights exact. Selecting one output cannot change it.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    moments <- function(X, w) {
        list(total = sum(w), score = crossprod(X, w), gram = crossprod(X, X * w))
    }
    check <- function(x, w, expected) {
        d <- data.frame(x = x)
        for (X in list(model.matrix(~ x, d), design_matrix(~ x, d))) {
            step <- design_prepare(moments, X, coefficients = NULL, rows = "w")
            z <- step(w = w)
            expect_identical(z$total, expected[1])
            mass <- c(sum(abs(w)), sum(abs(w * x)))
            expect_true(within_contract(z$score, expected, mass, n = length(x)))
            expect_true(within_contract(z$gram[1, ], expected, mass, n = length(x)))
            expect_identical(z$gram, t(z$gram))
            for (key in names(z)) expect_identical(step(w = w, outputs = key), z[key])
        }
    }
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        check(rep(1, 3), c(1e20, 1, -1e20), c(1, 1))
        if (isTRUE(.Machine$longdouble.digits > 53)) {
            h <- 2^-27
            check(c(1 - h, 1), c(1 + h, -1), c(h, -h*h))
        }
    }
})

## Opposite products of 1e40 leave a second-order error far above the unit
## between them, also in a sum by level and in the sum of the weights.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, w) {
        list(score = crossprod(X, w), gram = crossprod(X, X * w), total = sum(w))
    }
    for (n in c(4L, 131072L)) {
        d <- data.frame(x = rep(1, n), f = factor(c(rep("a", n - 1L), "b")))
        d$x[c(1L, n - 1L)] <- 1 + 2^-27
        X <- design_matrix(~ 0 + f + x, d)
        step <- design_prepare(products, X, coefficients = NULL, rows = "w")
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            check <- function(w) {
                z <- step(w = w)
                mass <- c(sum(abs(w[-n])), 0, sum(abs(w * d$x)))
                expect_true(within_contract(z$score, c(1, 0, 1), mass, c(0, 0, 520), n = n))
                expect_true(within_contract(z$total, 1, mass[1L], 0, n = n))
                expect_true(within_contract(z$gram[1, 3], 1, mass[3L], 2, n = n))
                expect_identical(z$gram, step(w = w, outputs = "gram")$gram)
                expect_identical(z$score, step(w = w, outputs = "score")$score)
            }
            w <- numeric(n)
            w[c(1L, 2L, n - 1L)] <- c(1e40, 1, -1e40)
            check(w)
            if (n > 4L && isTRUE(.Machine$longdouble.digits > 53)) {
                ## Only one worker encounters the tiny term. The large
                ## opposite products are on different workers.
                w[3L] <- 2^-1074
                check(w)
                w[2:4] <- c(1e16, 1, -1e16)
                check(w)

                ## Only the first worker crosses the range threshold.
                ## The products have opposite residuals of magnitude 2^-71.
                ## Rounding only one of them changes the answer.
                w[] <- 0
                w[c(1L, n - 1L)] <- c(1, -1) * (1 - 2^-44)
                w[3L] <- 2^-42
                z <- step(w = w)
                expect_identical(z$gram[1, 3], 2^-42)
                expect_identical(z$score[3], 2^-42)
                expect_identical(z$total, 2^-42)
            }
        }
    }
})

## Normal-range products. The residual and the rounded product cancel
## across worker boundaries.
if (isTRUE(.Machine$longdouble.digits > 53)) local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 131072L
    h <- 2^-27
    d <- data.frame(x = rep(1, n), f = factor(c(rep("a", n - 1L), "b")))
    d$x[1] <- 1 - h
    X <- design_matrix(~ 0 + f + x, d)
    f <- function(X, u, w) list(g = crossprod(X, u), H = crossprod(X, X * w))
    step <- design_prepare(f, X, coefficients = NULL, rows = c("u", "w"))
    w <- u <- numeric(n)
    w[c(1L, n - 1L)] <- c(1 + h, -1)
    u[c(2L, 3L, n - 1L)] <- c(1e40, 1, -1e40)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        z <- step(u = u, w = w)
        expect_true(within_contract(z$H[1, 3], -h*h, 2, 2, n = n))
        expect_identical(z$H, step(u = u, w = w, outputs = "H")$H)
        expect_true(within_contract(z$g, c(1, 0, 1), c(2e40, 0, 2e40), c(0, 0, 520), n = n))
    }
})

## A complete factor supplies the intercept in scores, symmetric Grams
## and either axis of a rectangular product. A retry must preserve the
## reduction order of an independent result sharing these designs.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 131072L
    i <- seq_len(n)
    d <- data.frame(x = as.double(i %% 5L - 2L),
                    f = factor(rep_len(c("a", "b", "c", "a", "c"), n)),
                    g = factor(i %% 7L))
    d$x[1:5] <- 1
    products <- function(X, Z, u, w) {
        list(score = crossprod(X, u), gram = crossprod(X, X * u),
             xz = crossprod(X, Z * w), zx = crossprod(Z, X * w))
    }
    X <- design_matrix(~ x + f + g, d)
    Z <- design_matrix(~ g + x * f, d)
    bind <- design_compile(products, designs = c("X", "Z"), rows = c("u", "w"), coefficients = NULL)
    step <- bind(list(X = X, Z = Z))
    w <- as.double(i %% 9L - 4L)
    ref <- products(model.matrix(~ x + f + g, d), model.matrix(~ g + x * f, d), w, w)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        z <- step(u = w, w = w)
        for (key in names(ref)) expect_identical(as.vector(z[[key]]), as.vector(ref[[key]]))

        ## Rounding either level before combining the margins loses 2^-34.
        ## In the Gram matrix, the intercept belongs to the numeric block.
        u <- numeric(n)
        u[c(1L, 4L, n)] <- c(2^20, 2^-34, -2^20)
        small <- step(u = u, w = u)
        for (key in c("score", "xz", "zx")) expect_identical(small[[key]][1], 2^-34)
        expect_true(within_contract(small$gram[1], 2^-34, 2^21, n = n))

        ## Terms of 1e40 leave a second-order error above the unit.
        u[] <- 0
        u[1:5] <- c(1e40, 1, -1e40, 1e20, -1e20)
        wide <- step(u = u, w = w)
        mass <- sum(abs(u))
        expect_true(within_contract(wide$score[1:2], c(1, 1), c(mass, mass), c(0, 520), n = n))
        expect_true(within_contract(wide$gram[1:2, 1], c(1, 1), c(mass, mass), n = n))
        expect_identical(wide$xz, z$xz)
        expect_identical(wide$zx, z$zx)
        expect_identical(wide$gram, step(u = u, w = w, outputs = "gram")$gram)
    }

    ## Unit weights cannot signal the risk in the numeric column.
    d$x[] <- 0
    d$x[1:5] <- u[1:5]
    step <- bind(list(X = design_matrix(~ x + f, d), Z = Z))
    z <- step(u = rep(1, n), w = w, outputs = c("score", "gram"))
    expect_true(within_contract(z$score[2], 1, sum(abs(u)), n = n))
    expect_true(within_contract(z$gram[1, 2], 1, sum(abs(u)), n = n))
})
