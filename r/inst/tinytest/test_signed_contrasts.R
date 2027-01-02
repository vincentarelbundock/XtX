if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))
    designs <- function(d, coding = "contr.sum") {
        list(X = design_matrix(~ x * f, d, contrasts.arg = list(f = coding)), Z = design_matrix(~ x + f, d))
    }
    moments <- function(X, Z, b, u, w) {
        eta <- drop(X %*% b)
        list(value = sum(eta * eta), score = crossprod(X, u),
             gram = crossprod(X, X * w), mixed = crossprod(X, Z * w))
    }
    bind <- design_compile(moments, designs = c("X", "Z"), rows = c("u", "w"))
    i <- 0:256
    x <- i %% 11 - 5
    f <- factor(i %% 3)
    D <- designs(data.frame(x, f))
    E <- rbind(c(1, 0), c(0, 1), c(-1, -1))[as.integer(f), ]
    M <- unname(cbind(1, x, E, x * E))
    Z <- unname(cbind(1, x, f == "1", f == "2"))
    w <- i %% 5 - 2
    u <- i %% 7 - 3
    b <- c(1L, 3L, -4L, 2L, 5L, -1L)
    step <- bind(D)
    for (beta in list(b, as.double(b) / 2)) {
        expect_identical(as.vector(D$X %*% beta), as.vector(M %*% beta))
        ref <- moments(M, Z, beta, u, w)
        expect_identical(lapply(moments(D$X, D$Z, beta, u, w), unname), ref)
        ref$score <- as.vector(ref$score)
        expect_identical(step(b = beta, u = u, w = w), ref)
    }
    g <- i %% 2 + 1
    grouped <- crossprod(D$X, D$Z * w, by = g)
    for (k in 1:2) {
        r <- g == k
        expect_identical(unname(grouped[, , k]), crossprod(M[r, ], Z[r, ] * w[r]))
    }

    ## An implicit zero still multiplies an exceptional response.
    for (bad in c(Inf, NA_real_, NaN)) {
        v <- replace(u, 1L, bad)
        expect_identical(unname(crossprod(D$X, v)), crossprod(M, v))
        expect_identical(unname(crossprod(D$X, D$X * v)), crossprod(M, M * v))
    }

    ## On the last level both signed interactions equal -x. In the
    ## weighted square the 2^200, 2^161 and 2^120 terms cancel exactly.
    ## The unit of a projection is below its error.
    d <- data.frame(x = c(2^100 * (1 + 2^-40), 2^60, 1, 2^100, 0, 0), f = factor(c(3, 3, 3, 3, 1, 2)))
    D <- designs(d)
    u <- c(1, 0, 1, -(1 + 2^-40), 0, 0)
    w <- c(1, -1, 1, -(1 + 2^-39), 0, 0)
    b <- c(1, 1, 0, 0, 1, 0)
    mass <- as.vector(abs(as.matrix(D$X)) %*% abs(b))
    expect_true(within_contract(as.vector(D$X %*% b), rep(1, 6), mass, 6))
    error <- 6 * 2^-53 * mass
    step <- bind(D)
    for (out in list(moments(D$X, D$Z, b, u, w), step(b = b, u = u, w = w))) {
        expect_true(within_contract(out$value, 6, sum((1 + error)^2), under = sum(2 * error + error^2)))
        expect_identical(as.vector(out$score)[5:6], c(-1, -1))
        expect_identical(unname(out$gram[5:6, 5:6]), matrix(1, 2, 2))
        expect_identical(unname(out$mixed[5:6, 2]), c(-1, -1))
    }

    ## A nonunit contrast rounds each entry first. Factoring out 0.3
    ## would erase the residual of round(3 * 0.3) minus three copies of 0.3.
    d <- data.frame(x = c(3, -1, -1, -1, 0, 0), f = factor(c(1, 1, 1, 1, 2, 3)))
    C <- rbind(c(0.3, 0), c(0, 1), c(-1, -1))
    D <- designs(d, C)
    one <- rep(1, 6)
    expect_identical(unname(crossprod(D$X)[1, 5]), -2^-54)
    expect_identical(bind(D)(b = b, u = one, w = one)$score[5], -2^-54)
})

local({
    d <- data.frame(x = c(1, 1, 1, 2, 3), f = factor(c(3, 3, 3, 1, 2)))
    X <- design_matrix(~ x * f, d, contrasts.arg = list(f = contr.sum(3)))
    w <- c(2^60, 1, -2^60, 2, -1)
    M <- model.matrix(~ x * f, d, contrasts.arg = list(f = contr.sum(3)))
    expect_true(within_contract(unname(gram_diagonal(X, w)), c(2, 0, 3, 0, 9, -8), colSums(abs(M * w * M))))
    for (bad in c(Inf, NaN, NA_real_)) {
        w <- c(1, 1, 1, bad, 1)
        expect_identical(unname(gram_diagonal(X, w)), unname(colSums(M * (w * M))))
    }
})
