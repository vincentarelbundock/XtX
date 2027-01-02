## Dense rectangular products, with references independent of BLAS.
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))
    check <- function(A, B, expected, under = 0 * expected) {
        mass <- crossprod(abs(A), abs(B))
        X <- design_matrix(A)
        Y <- design_matrix(B)
        for (threads in c(1L, if (at_home()) 4L)) {
            options(xtx.threads = threads)
            expect_true(within_contract(unname(crossprod(X, B)), expected, mass, under = under))
            expect_true(within_contract(unname(crossprod(X, Y)), expected, mass, under = under))
            expect_true(within_contract(unname(crossprod(Y, X)), t(expected), t(mass), under = t(under)))
        }
    }

    n <- 16387L
    i <- seq_len(n) - 1L
    A <- (outer(i * 7, 0:10, "+") %% 29 - 14) / 8
    B <- (outer(i * 13, 0:4, "+") %% 23 - 11) / 4
    A[1, ] <- A[n, ] <- seq_len(11L)
    B[, 1] <- 1
    B[, 2] <- 0
    B[n %/% 2L + 1L, 2] <- 1
    ## The first and last rows cancel in these columns. Removing them
    ## before summation leaves only small, exactly representable terms.
    B[c(1, n), 1:2] <- 0
    expected <- vapply(seq_len(ncol(B)), function(j) colSums(A * B[, j]), numeric(ncol(A)))
    B[c(1, n), 1:2] <- c(2^60, -2^60)
    check(A, B, expected)

    ## Opposite overflowing products leave 3. Two other cells overflow
    ## for real. Two half-subnormal products sum to one subnormal, or to zero.
    n <- 8195L
    A <- matrix(0, n, 4L)
    B <- matrix(0, n, 2L)
    A[1, 1:2] <- 2^700
    A[n, c(1, 4)] <- -2^700
    B[c(1, n), 1] <- 2^400
    A[4097, 1] <- 3
    B[4097, ] <- c(1, -2)
    A[n - 2:1, 3] <- 2^-600
    B[n - 2:1, 2] <- 2^-475
    B[n, 2] <- 2^-700
    expected <- rbind(c(3, -7), c(Inf, 0), c(0, 2^-1074), c(-Inf, -1))
    check(A, B, expected, under = ifelse(expected == 2^-1074, 2^-1074, 0))
})
