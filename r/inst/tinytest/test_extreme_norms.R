library(XtX)
source("helpers.R")

## The squares of a small column underflow before its products with a large
## one do. Powers of two scale all sums exactly, so that each cell of the
## scaled product has a known value, up to the error of its class.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    i <- seq_len(300L)
    Z <- cbind(sin(i), cos(3 * i), sin(i^2 / 7), cos(i / 11), sin(5 * i + 1))
    Z <- rbind(Z, Z %*% diag(c(1, -1, 1, -1, 1)))
    Z[7L, ] <- Z[7L, ] * (1 + 2^-30)
    w <- rep(1 + sin(i)^2, 2L)
    g <- factor(rep(i %% 3L, 2L))
    N <- model.matrix(~ g)
    F <- design_matrix(~ g, data.frame(g))
    close <- function(x, y) all(is.finite(x)) && all(abs(x - y) <= 2^-25 * abs(y))
    for (small in c(-550, -700)) for (threads in 1:2) {
        options(xtx.threads = threads)
        size <- 2^c(small, 500, 0, small, 500)
        both <- outer(c(small, 500, 0, small, 500), c(small, 500, 0, small, 500), `+`)
        keep <- both > -1000 & both < 1000
        X <- design_matrix(Z %*% diag(size))
        for (v in list(NULL, w)) {
            reference <- unname(if (is.null(v)) crossprod(design_matrix(Z)) else crossprod(design_matrix(Z), design_matrix(Z) * v))
            G <- unname(if (is.null(v)) crossprod(X) else crossprod(X, X * v))
            mass <- crossprod(abs(Z), abs(if (is.null(v)) Z else Z * v))
            ## (the reference has the same error as the scaled product)
            expect_true(within_contract(G[keep] * 2^-both[keep], reference[keep], mass[keep], 2 * 520, n = nrow(Z)))
        }
        S <- unname(crossprod(F, X * (w * 2^400)))
        reference <- unname(crossprod(F, design_matrix(Z) * w))
        expect_true(close(S %*% diag(1 / size) * 2^-400, reference))
        S <- unname(crossprod(X, Z[, 2L] * 2^400))
        expect_true(close(S / size * 2^-400, unname(crossprod(design_matrix(Z), Z[, 2L]))))
    }
})

# x^2 is zero in double precision, but w x^2 is not.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 300L
    x <- rep(c(1, -2, 3), length.out = n)
    by <- rep(0:1, length.out = n)
    w <- rep(c(1, 2, 4, 2), length.out = n)
    X <- design_matrix(~ 0 + x, data.frame(x = x * 2^-550))
    for (threads in c(1L, 3L)) {
        options(xtx.threads = threads)
        G <- crossprod(X, X * (w * 2^500), by = by)
        expect_identical(c(G[[1L]], G[[2L]]) * 2^600, as.vector(tapply(w * x^2, by, sum)))
    }
})
