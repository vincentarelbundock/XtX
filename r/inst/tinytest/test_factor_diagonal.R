library(XtX)
quadratic_diagonal <- XtX:::quadratic_diagonal
set.seed(15)
n <- 35017L
D <- design_matrix(~ x * g, data.frame(x = rnorm(n), g = factor(sample(letters[1:4], n, TRUE))))
X <- as.matrix(D)
p <- ncol(X)
pivot <- sample.int(p)
q <- qr(X[, pivot])
R <- qr.R(q)
h <- unname(rowSums(qr.Q(q)^2))
solved <- backsolve(R, t(as.matrix(D)[, pivot, drop = FALSE]), transpose = TRUE)
expect_equal(unname(colSums(solved^2)), h)
old <- options(xtx.threads = 1L)
for (threads in c(1L, 4L)) {
    options(xtx.threads = threads)
    for (a in list(X, D)) {
        expect_equal(quadratic_diagonal(a, factor = R, pivot = pivot), h)
        expect_equal(quadratic_diagonal(a, factor = chol(crossprod(X), pivot = TRUE)), h)
    }
    z <- design_fuse({
        U <- chol(crossprod(D))
        list(sqrt(quadratic_diagonal(D, factor = U)), D %*% rep(1, p))
    })
    expect_equal(z[[1]], sqrt(h))
    expect_equal(as.numeric(z[[2]]), unname(rowSums(X)))
}
options(old)
x <- diag(2)
for (r in list(matrix(0, 2, 2), matrix(1, 2, 2), diag(c(Inf, 1)), diag(3))) {
    expect_error(quadratic_diagonal(x, factor = r))
}
for (j in list(c(1, 1), c(1, 3), c(1.5, 2), 1, c(0, 2))) {
    expect_error(quadratic_diagonal(x, factor = x, pivot = j))
}
expect_error(quadratic_diagonal(x, x, factor = x))
expect_equal(quadratic_diagonal(matrix(0, 3, 0), factor = diag(0)), numeric(3))
expect_equal(quadratic_diagonal(matrix(0, 0, 2), factor = x), numeric())
expect_equal(quadratic_diagonal(x, factor = diag(c(1, -1e-12))), c(1, 1e24))

## A categorical partition is exact across all terms. It is reusable by
## other operations and follows the rows when they are permuted.
old <- options(xtx.dedup = "auto")
d <- data.frame(g = factor(rep(1:7, 600)), h = factor(rep(1:5, 840)), x = rep(1:4, 1050))
D <- design_matrix(~ g * h, d)
p <- ncol(D)
pivot <- sample.int(p)
U <- chol(crossprod(matrix(rnorm(p*p), p)) + diag(p))
check_factor <- function(a) {
    ref <- unname(rowSums((as.matrix(a)[, pivot, drop = FALSE] %*% solve(U))^2))
    expect_equal(quadratic_diagonal(a, factor = U, pivot = pivot), ref)
}
check_factor(D)
expect_equal(length(D$cache$groups$first), 35L)
expect_identical(D$cache$groups$map[D$cache$groups$first], seq_len(35L))
check_factor(D[sample.int(nrow(D), 900, replace = TRUE), ])
check_factor(D * seq_len(nrow(D)))
options(xtx.dedup = FALSE)
A <- design_matrix(~ g * h, d)
check_factor(A)
expect_true(is.null(A$cache$groups))
options(xtx.dedup = "auto")
M <- design_matrix(~ g * x, d)
p <- ncol(M)
pivot <- sample.int(p)
U <- diag(p)
check_factor(M)
expect_true(is.null(M$cache$groups))
options(xtx.dedup = TRUE)
check_factor(M)
expect_equal(length(M$cache$groups$first), 28L)
options(xtx.dedup = "auto")
check_factor(M)
options(old)

## When the number of possible patterns reaches n there is no guarantee.
## In particular, a real-valued slope must never be grouped by its factor.
old <- options(xtx.dedup = "auto")
A <- design_matrix(~ g + h, d[1:35, ])
invisible(quadratic_diagonal(A, factor = diag(ncol(A))))
expect_true(is.null(A$cache$groups))
d$y <- rnorm(nrow(d))
d$z <- d$y + 1e-9 * rnorm(nrow(d))
M <- design_matrix(~ (y + z) * g, d[rep(1:420, 10), ])
q <- qr(as.matrix(M), tol = 0)
U <- qr.R(q)
options(xtx.dedup = FALSE)
direct <- quadratic_diagonal(M, factor = U)
representatives <- quadratic_diagonal(M[seq_len(420), ], factor = U)
options(xtx.dedup = TRUE)
reused <- quadratic_diagonal(M, factor = U)
expect_identical(reused, rep(representatives, 10))
## BLAS can round the tail of a shorter panel differently. Compare each
## layout to the independently computed projection at the scale of the
## conditioning of this deliberately near-singular design.
truth <- unname(rowSums(qr.Q(q)^2))
tol <- kappa(U, exact = TRUE) * .Machine$double.eps
expect_equal(direct, truth, tolerance = tol)
expect_equal(reused, truth, tolerance = tol)
expect_equal(length(M$cache$groups$first), 420L)
options(old)

## Exact zero dependencies, non-contiguous pivoted blocks and a mixture
## of direct and reduced rows in the same panel.
n <- 12007L
d <- data.frame(g = factor(sample.int(23, n, TRUE)), x = rnorm(n), y = rnorm(n))
D <- design_matrix(~ 0 + g + g:x + g:y, d)
pivot <- sample.int(ncol(D))
X <- as.matrix(D)[, pivot]
U <- chol(crossprod(X))
old <- options(xtx.threads = 1L)
for (coupled in c(FALSE, TRUE)) {
    if (coupled) {
        j <- which(colSums(abs(X[X[, 1] != 0, , drop = FALSE])) == 0)[1]
        U[1, j] <- -7
    }
    truth <- unname(colSums(forwardsolve(t(U), t(X))^2))
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        expect_equal(design_fuse({quadratic_diagonal(D, factor = U, pivot = pivot)}), truth)
    }
}
options(old)
D <- design_matrix(~ 0 + g + g:x, data.frame(g = factor(c("a","b","c","a","c","b")), x = 0:5))
U <- diag(ncol(D))
U[1:2, 2] <- 1e-100
z <- quadratic_diagonal(D, factor = U)
expect_equal(z[c(1, 3, 4, 5)], c(2, 5, 11, 17))
expect_equal(z[c(2, 6)], rep(1e200, 2))
