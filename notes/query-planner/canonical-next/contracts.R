## Recheck numerical boundaries of replacing solve with factor operations.
A <- diag(c(1, 1e-18))
R <- chol(A)
stopifnot(is.matrix(R), inherits(try(solve(A), silent = TRUE), "try-error"))
stopifnot(is.finite(determinant(A, logarithm = TRUE)$modulus))
stopifnot(identical(dim(solve(A, tol = 0)), c(2L,2L)))
X <- cbind(1, 1:5, 1:5)
q <- qr(X)
y <- seq_len(nrow(X))
stopifnot(q$rank == 2, is.na(qr.coef(q, y)[3]),
          max(abs(qr.fitted(q, y) + qr.resid(q, y) - y)) < 1e-12,
          qr(X, LAPACK = TRUE)$rank == 3)
A <- diag(2)
b <- c(1, 2)
stopifnot(is.vector(solve(A,b)), is.matrix(solve(A) %*% b))
z <- matrix(0, 2, 2)
stopifnot(determinant(z)$modulus == -Inf,
          inherits(try(solve(z, b), silent=TRUE), "try-error"))
