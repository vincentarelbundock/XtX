library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))

    d <- data.frame(x = c(2, -1, 0, 1, -2, 3), f = factor(c("a", "b", "c", "c", "b", "a")))
    contrast <- list(f = "contr.sum")
    M <- model.matrix(~ x * f, d, contrasts.arg = contrast)
    D <- design_matrix(~ x * f, d, contrasts.arg = contrast)
    j <- c(6L, 1L, 2L, 6L, 4L, 1L)
    A <- unname(M[, j])
    B <- cbind(first = 1:6, second = 6:1)
    w <- c(2, 1, -1, 0, 1, 2)

    big <- 2^60
    for (X in list(D, design_matrix(M))) {
        S <- X[, j]
        expect_identical(S %*% B, A %*% B)
        expect_identical(S %*% B[, 1L], A %*% B[, 1L])
        expect_identical(S %*% (w != 0), A %*% as.double(w != 0))
        expect_identical(unname(rowSums(S)), rowSums(A))
        expect_equal(unname(rowMeans(S)), rowMeans(A))
        expect_identical(((w * X - X) * 2)[, j] %*% B, ((w * A - A) * 2) %*% B)

        ## Collapsing the coefficients of x into one double loses the unit.
        expect_identical(drop(X[, c(2, 2, 2)] %*% c(big, 1, -big)), d$x)
        V <- cbind(residual = c(big, 3, 1, -big), second = c(1, -2, 3, 1))
        expect_identical(X[, c(2, 1, 2, 2)] %*% V,
                         cbind(residual = d$x + 3, second = 5 * d$x - 2))

        expect_identical(S[, integer()] %*% matrix(numeric(), 0L, 2L), matrix(0, nrow(A), 2L))
        expect_identical(S %*% matrix(numeric(), 6L, 0L), matrix(0, nrow(A), 0L))
        expect_identical(S[integer(), ] %*% B, A[integer(), ] %*% B)
    }

    ## An omitted nonfinite entry never meets a zero coefficient. For
    ## selected entries let base R decide which missing payload survives.
    Z <- cbind(x = 1:5, a = c(NA_real_, NaN, Inf, NA_real_, NaN), b = c(0, 0, 1, NaN, NA_real_))
    C <- cbind(one = c(1, 1, 0), zero = c(0, 0, 0))
    for (X in list(design_matrix(Z), design_matrix(~ 0 + Z, list(Z = Z), na.action = stats::na.pass))) {
        expect_identical(X[, c(1, 1)] %*% c(1, 2), Z[, c(1, 1)] %*% c(1, 2))
        k <- c(2, 3, 1)
        expect_identical(X[, k] %*% C, Z[, k] %*% C)
    }

    ## Row sums are projections. The fourth column is omitted.
    W <- design_matrix(cbind(c(big, -big), 1, c(-big, big), Inf))
    expect_true(within_contract(unname(rowSums(W[, 1:3])), c(1, 1), 2 * big + 1, 3))

    ## Multiplying the two scales first would overflow.
    tiny <- design_matrix(cbind(c(2^-600, -2^-600), 0))
    expect_identical(drop(((tiny * 2^600) * 2^600)[, 1] %*% 1), c(2^600, -2^600))

    expect_error(D[, j] %*% 1:5, "non-conformable")
    expect_error(D[, j] %*% letters[1:6], "non-numeric")
    expect_error(D[, j] %*% c(1:5, Inf), "finite")
    expect_error(D[, j] %*% c(1:5, NA_real_), "finite")
    expect_error(.Call(XtX:::C_xtx_jac_project, D, 0L, matrix(1), NULL, 1L), "column index")

    options(matprod = "internal")
    expect_identical(design_matrix(M)[, j] %*% B, A %*% B)
})
