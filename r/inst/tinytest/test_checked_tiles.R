library(XtX)
source("helpers.R")

local({
    old <- options(matprod = "default", xtx.threads = 1L)
    on.exit(options(old))
    ## A short final panel cancels the first panel up to the rounding of
    ## a product. The interior has an exact integer reference.
    n <- 1051L
    h <- 2^-27
    for (p in c(255L, 257L)) {
        basis <- matrix(as.double(seq_len(7L * (p - 2L)) %% 11L - 5L), 7L)
        rows <- rep_len(1:7, n)
        X <- cbind(0, basis[rows, ], 0)
        X[c(1L, n), 1L] <- c(1 + h, -1)
        X[c(1L, n), p] <- c(1 - h, 1)
        ref <- base::crossprod(basis, tabulate(rows) * basis)
        D <- design_matrix(X)
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            got <- unname(crossprod(D))
            expect_identical(got, t(got))
            expect_identical(got[-c(1L, p), -c(1L, p)], ref)
            expect_true(within_contract(got[1L, p], -h^2, 2, n = n, largest = max(X^2)))
        }
    }
})
