if (!at_home()) exit_file("at home only: not run on CRAN")
# Raw matrices, dense designs and scaled designs share checked arithmetic.
library(XtX)
set.seed(3)
ref <- function(X, V) rowSums((X %*% V) * X)
near <- function(got, X, V) {
    scale <- rowSums((abs(X) %*% abs(V)) * abs(X)) + 1e-300
    is.null(names(got)) && max(abs(got - ref(X, V)) / scale) < 1e-14
}
for (p in c(1L, 2L, 7L, 40L)) {
    for (n in c(1L, 5L, 3000L)) {
        X <- matrix(rnorm(n * p), n)
        s <- rnorm(n)
        S <- crossprod(matrix(rnorm(p * p), p))
        for (V in list(S, matrix(rnorm(p * p), p))) { # (also not symmetric)
            D <- design_matrix(X)
            expect_true(near(quadratic_diagonal(X, V), X, V))
            expect_true(near(quadratic_diagonal(D, V), X, V))
            expect_true(near(quadratic_diagonal(s * D, V), s * X, V))
        }
    }
}
colnames(X) <- paste0("x", seq_len(p))
rownames(X) <- seq_len(n)
expect_null(names(quadratic_diagonal(X, S)))
expect_equal(quadratic_diagonal(matrix(1:6, 3L), matrix(1:4, 2L)), ref(matrix(1:6, 3L), matrix(1:4, 2L)))

# Missing payloads are repaired without sending finite rows to host arithmetic.
big <- X
big[1:3, 1L] <- c(NA_real_, NaN, Inf)
i <- 1:3
for (A in list(big, design_matrix(big))) {
    got <- quadratic_diagonal(A, S)
    expect_identical(got[i], unname(ref(big[i, ], S)))
    expect_true(near(got[-i], big[-i, ], S))
}

# Large finite projections with a tiny V still have a finite final product.
huge <- cbind(c(2^600, -2^601), c(-2^601, 2^600))
for (A in list(huge, design_matrix(huge))) {
    expect_identical(quadratic_diagonal(A, diag(2) * 2^-1000), rep(5 * 2^200, 2L))
    expect_identical(quadratic_diagonal(A, diag(2)), c(Inf, Inf))
}
expect_identical(quadratic_diagonal(X[0L, ], S), numeric())
expect_identical(quadratic_diagonal(X[, 0L], S[0L, 0L]), numeric(n))
