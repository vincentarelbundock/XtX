if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    set.seed(914)
    ## Either side of a full panel and a short last panel on several workers.
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        for (n in c(4095L, 4096L, 4097L, 16385L)) {
            for (p in 14:15) {
                M <- matrix(rnorm(n * p), n, dimnames = list(NULL, letters[seq_len(p)]))
                D <- design_matrix(M)
                b <- setNames(rnorm(p), colnames(M))
                u <- rnorm(n)
                for (B in list(b, cbind(fit = b))) {
                    ## Most rows agree to the last bit. Without a scale, a single
                    ## row near zero would be compared to itself.
                    expect_equal(D %*% B, M %*% B, tolerance = 1e-11, scale = 1)
                }
                for (U in list(u, cbind(score = u))) {
                    expect_equal(crossprod(D, U), crossprod(M, U), tolerance = 1e-11)
                }
            }
        }
    }

    ## Prediction drops observation labels and retains coefficient matrix
    ## column names. A transpose product retains the design column names.
    M <- cbind(x = 1:3, z = c(0, -1, 2))
    rownames(M) <- c("i", "j", "k")
    D <- design_matrix(M)
    b <- c(x = 2, z = -1)
    u <- c(i = 2, j = 0, k = -1)
    expect_identical(D %*% b, unname(M %*% b))
    expect_identical(D %*% cbind(fit = b), unname(M) %*% cbind(fit = b))
    expect_identical(t(D) %*% u, crossprod(M, u))
    expect_identical(crossprod(D, cbind(score = u)), crossprod(M, cbind(score = u)))

    ## Nonfinite coefficients are invalid. A missing response, in contrast,
    ## participates in the product even at a zero design entry.
    expect_error(D %*% c(1, Inf))
    u[1] <- NA_real_
    expect_identical(crossprod(D, u), crossprod(M, u))

    ## Even a zero multiplier must not hide a missing design entry.
    missing <- unname(M)
    missing[1, 2] <- NA_real_
    expect_identical(design_matrix(missing) %*% c(1, 0), missing %*% c(1, 0))
    expect_equal(unname(crossprod(design_matrix(missing), c(0, 1, 1))),
                 unname(crossprod(missing, c(0, 1, 1))))

    ## Every column has exact sum one regardless of the row order.
    ## Both orientations lose the unit within the error of their class,
    ## including the short final row panel.
    set.seed(16)
    A <- matrix(0, 133L, 8193L)
    for (j in seq_len(ncol(A))) A[sample(nrow(A), 3L), j] <- c(2^54, -2^54, 1)
    ones <- rep(1, nrow(A))
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        mass <- 2^55 + 1
        expect_true(within_contract(as.vector(crossprod(design_matrix(A), ones)), rep(1, ncol(A)), mass, n = nrow(A)))
        Y <- cbind(positive = ones, negative = -ones)
        target <- matrix(rep(c(1, -1), each = ncol(A)), ncol = 2L)
        expect_true(within_contract(unname(crossprod(design_matrix(A), Y)), target, mass, n = nrow(A)))
        expect_true(within_contract(unname(crossprod(design_matrix(A), design_matrix(Y))), target, mass, n = nrow(A)))
        expect_true(within_contract(design_matrix(t(A)) %*% ones, matrix(1, ncol(A)), mass, nrow(A)))
    }

    ## Respect an explicitly chosen accumulation order under cancellation.
    old_product <- options(matprod = "internal")
    on.exit(options(old_product), add = TRUE)
    A <- cbind(x = c(2^53, 1, -2^53), y = c(2^-600, 0, 0))
    ones <- rep(1, 3L)
    expect_identical(crossprod(design_matrix(A), ones), crossprod(A, ones))
    expect_identical(design_matrix(t(A)) %*% ones, unname(t(A) %*% ones))
})
