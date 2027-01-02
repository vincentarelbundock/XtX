## Few rows and many columns: threads share the columns of one result.
## Taller designs share the rows. Both agree with base R.
library(XtX)
source("helpers.R")
library(tinytest)
old <- options(xtx.threads = 1L)
close_to <- function(a, b, X, Y = X, w = 1) {
    size <- sqrt(outer(colSums(abs(w) * X^2), colSums(abs(w) * Y^2)))
    expect_true(all(abs(unname(a) - unname(b)) <= 1e-13 * size))
}
set.seed(48)
for (n in c(700L, 3000L)) {
    M <- matrix(rnorm(n * 290), n)
    M[, 3] <- M[, 2] * c(1, -1)     # a sum that nearly vanishes
    X <- M[, 1:150]
    Y <- M[, 151:290]
    Dx <- design_matrix(X)
    Dy <- design_matrix(Y)
    w <- rnorm(n)
    for (threads in c(1L, 2L, 3L)) {
        options(xtx.threads = threads)
        G <- crossprod(Dx)
        close_to(G, base::crossprod(X), X)
        expect_identical(G, t(G))
        H <- crossprod(Dx, w * Dx)
        close_to(H, base::crossprod(X, w * X), X, w = w)
        expect_identical(H, t(H))
        close_to(crossprod(Dx, Dy), base::crossprod(X, Y), X, Y)
        close_to(crossprod(Dx, w * Dy), base::crossprod(X, w * Y), X, Y, w = w)
    }
    ## A missing value reaches the same cells on any number of threads.
    X[5, 140] <- NA
    options(xtx.threads = 2L)
    expect_identical(unname(is.na(crossprod(design_matrix(X)))), unname(is.na(base::crossprod(X))))
}

## The numbers of one output do not depend on the others, nor on what the
## memory of the result held before.
n <- 900L
X <- matrix(rnorm(n * 140), n)
step <- design_prepare(function(X, w) {
    list(score = crossprod(X, w), gram = crossprod(X, X * w), plain = crossprod(X))
}, X, rows = "w", coefficients = NULL)
w <- rnorm(n)
for (threads in 1:2) {
    options(xtx.threads = threads)
    all <- step(w = w)
    for (i in 1:5) expect_identical(step(w = w), all)
    for (key in names(all)) expect_identical(step(w = w, outputs = key), all[key])
}

## Group sums of strips of four columns, and of a last column alone. Zeros
## need an estimate of their own, and missing values the host's arithmetic.
n <- 5000L
w <- rnorm(n)
for (p in c(1L, 4L, 5L, 11L)) for (G in c(3L, 2500L)) for (threads in 1:2) {
    options(xtx.threads = threads)
    g <- c(seq_len(G), sample.int(G, n - G, TRUE))
    X <- matrix(rnorm(n * p), n)
    X[sample(length(X), length(X) / 2)] <- 0
    expect_equal(unname(rowsum(design_matrix(X), g)), unname(base::rowsum(X, g)), tolerance = 1e-12)
    expect_equal(unname(rowsum(w * design_matrix(X), g)), unname(base::rowsum(w * X, g)), tolerance = 1e-12)
    whole <- round(4 * X)
    expect_identical(unname(rowsum(design_matrix(whole), g)), unname(base::rowsum(whole, g)))
    X[7L, p] <- NA
    X[9L, 1L] <- Inf
    S <- rowsum(design_matrix(X), g)
    expect_identical(unname(is.na(S)), unname(is.na(base::rowsum(X, g))))
    expect_identical(unname(is.infinite(S)), unname(is.infinite(base::rowsum(X, g))))
}

## Sorted rows of one level add up in registers first. The order of the rows
## must not matter beyond rounding, nor at all for whole numbers.
n <- 3001L
d <- data.frame(x = rnorm(n), z = rnorm(n), f = factor(sample.int(40L, n, TRUE)), g = factor(sample.int(300L, n, TRUE)))
w <- runif(n)
u <- rnorm(n)
for (key in c("f", "g")) {
    o <- order(d[[key]])
    form <- reformulate(c("x", "z", key))
    A <- design_matrix(form, d)
    B <- design_matrix(form, d[o, ])
    M <- model.matrix(form, d)
    expect_equal(crossprod(A), crossprod(B), tolerance = 1e-12)
    expect_equal(unname(crossprod(B, w[o] * B)), unname(crossprod(M, w * M)), tolerance = 1e-12)
    expect_equal(unname(crossprod(B, u[o])), unname(crossprod(M, u)), tolerance = 1e-11)
    expect_equal(unname(rowsum(design_matrix(~ x + z, d[o, ]), d[[key]][o])),
                 unname(base::rowsum(M[, 1:3], as.integer(d[[key]]))), tolerance = 1e-11)
    expect_identical(unname(crossprod(B, round(9 * u[o]))[-(2:3), ]), unname(crossprod(M, round(9 * u))[-(2:3), ]))
}

## A score near zero has the error of its terms, also after an exchange of
## rows (each of the two scores), and with a large cancellation.
X <- matrix(rnorm(4000L * 3L), 4000L)
u <- qr.resid(qr(X), rnorm(4000L))
o <- sample.int(4000L)
expect_true(within_contract(crossprod(design_matrix(X), u), crossprod(design_matrix(X[o, ]), u[o]),
                            crossprod(abs(X), abs(u)), 2 * 520, n = 2 * 4000, largest = max(abs(X * u))))
got <- drop(crossprod(design_matrix(cbind(c(2^60, rep(0, 97), 1, -2^60), 1)), rep(1, 100)))
expect_true(within_contract(unname(got), c(1, 100), c(2^61 + 1, 100), n = 100))

## Many groups: each column has its own table of sums.
n <- 30000L
X <- matrix(rnorm(20 * n), n)
g <- sample.int(1e5L, n, TRUE)
g[1:2] <- c(1L, 1e5L)
g[3:4] <- g[5]
X[3:5, 2] <- c(2^60, 1, -2^60)
f <- factor(g, levels = seq_len(1e5L))
reference <- base::rowsum(X, g)
for (threads in 1:2) {
    options(xtx.threads = threads)
    S <- rowsum(design_matrix(X), f)
    at <- match(rownames(reference), rownames(S))
    expect_false(anyNA(at))
    keep <- rownames(reference) != as.character(g[5])
    expect_equal(unname(S[at, ][keep, ]), unname(reference[keep, ]), tolerance = 1e-15)
    expect_identical(unname(S[as.character(g[5]), 2]), 1 + sum(X[setdiff(which(g == g[5]), 3:5), 2]))
}

## Columns of one sign that hardly overlap, and groups where a column has
## only zeros. Cells far below the norms of their columns stay accurate.
n <- 6000L
at <- outer(runif(n), seq(0, 1, length.out = 10L), "-")
B <- pmax(1 - abs(at) * 8, 0)^12
D <- matrix(as.numeric(runif(6L * n) < 0.05), n)
g <- sample.int(1500L, n, TRUE)
u <- rnorm(n)
long <- function(x, y) sum(sort(x * y))
exact <- outer(1:10, 1:10, Vectorize(function(i, j) long(B[, i], B[, j])))
expect_true(min(exact[exact > 0]) < 1e-16 * max(exact))
d <- data.frame(u = u)
d$B <- B
d$D <- D
for (threads in c(1L, 4L)) {
    options(xtx.threads = threads)
    for (X in list(design_matrix(B), design_matrix(~ 0 + B, d))) {
        G <- unname(crossprod(X))
        expect_true(all(abs(G - exact) <= 1e-12 * exact))
        expect_identical(G, t(G))
        W <- unname(crossprod(X, abs(u) * X))
        W2 <- outer(1:10, 1:10, Vectorize(function(i, j) long(B[, i] * B[, j], abs(u))))
        expect_true(all(abs(W - W2) <= 1e-12 * W2))
    }
    for (X in list(design_matrix(unname(cbind(D, u))), design_matrix(~ 0 + D + u, d))) {
        expect_equal(unname(rowsum(X, g)), unname(base::rowsum(cbind(D, u), g)), tolerance = 1e-14)
        S <- unname(rowsum(u * X, g))
        R <- unname(base::rowsum(u * cbind(D, u), g))
        expect_equal(S, R, tolerance = 1e-14)
        ## Only a sum without any term is zero.
        expect_identical(S == 0, unname(base::rowsum(1 * (cbind(D, u) != 0), g)) == 0)
    }
}
options(old)
