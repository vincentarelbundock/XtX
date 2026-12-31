if (!at_home()) exit_file("at home only: not run on CRAN")
# diag(X V X') of a matrix and of a design made from one: the core's product
# by blocks of rows, and the products as written for values out of its bounds.
library(XtX)
quadratic_diagonal <- XtX:::quadratic_diagonal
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

# out of the bounds of the kernel
kernel <- function(X, V) .Call(XtX:::C_xtx_dense_quad, X, V, 1L)
big <- X
big[2L, 1L] <- NaN
big[3L, 1L] <- Inf
huge <- 1e200 * X[, 1:2]
expect_null(kernel(big, S))
expect_null(kernel(huge, diag(2)))
expect_identical(quadratic_diagonal(big, S), unname(ref(big, S)))
expect_identical(quadratic_diagonal(huge, diag(2) * 1e-300), unname(ref(huge, diag(2) * 1e-300)))
expect_identical(quadratic_diagonal(X[0L, ], S), numeric())
expect_identical(quadratic_diagonal(X[, 0L], S[0L, 0L]), numeric(n))
