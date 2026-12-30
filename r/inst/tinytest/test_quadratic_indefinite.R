## quadratic_diagonal(D, V) is rowSums((X %*% V) * X) for any finite V: the
## remote design must agree with the dense computation when V is not
## positive semi-definite (it used to keep only the positive eigenvalues of
## V) and when V is not symmetric (only its symmetric part matters).
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

d <- data.frame(id = 1:2, y = c(0, 0), x = c(0, 2))
V <- diag(c(1, -1))
expect_equal(quadratic_diagonal(design_matrix(y ~ x, d), V), c(1, -3))

set.seed(7)
n <- 60
d2 <- data.frame(id = seq_len(n), y = 0, x = rnorm(n), f = gl(5, n / 5))
D2 <- design_matrix(y ~ x * f, d2)
X2 <- as.matrix(D2)
p <- ncol(X2)
A <- matrix(rnorm(p * p), p)
Vs <- list(
    indefinite = diag(rep(c(1, -2), length.out = p)),
    negative = -crossprod(A),
    asymmetric = A,
    semidefinite = tcrossprod(A[, 1:2]),
    zero = matrix(0, p, p),
    symmetric = A + t(A)
)
ref <- lapply(Vs, function(V) unname(rowSums((X2 %*% V) * X2)))
for (nm in names(Vs)) {
    expect_equal(quadratic_diagonal(D2, Vs[[nm]]), ref[[nm]], info = nm)
}

if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    DBI::dbWriteTable(con, "d2", d2)
    rows <- function(col) {
        out <- as.data.frame(col, keep = "id")
        out[[2L]][order(out$id)]
    }
    R <- design_matrix(y ~ x, con, table = "d")
    expect_equal(rows(quadratic_diagonal(R, V)), c(1, -3))
    R2 <- design_matrix(y ~ x * f, con, table = "d2")
    for (nm in names(Vs)) {
        expect_equal(rows(quadratic_diagonal(R2, Vs[[nm]])), ref[[nm]], tolerance = 1e-10, info = nm)
    }
    ## scaled rows: the scale enters both factors of the form
    w <- design_column(R2, "x")
    expect_equal(rows(quadratic_diagonal(w * R2, Vs$indefinite)), d2$x^2 * ref$indefinite, tolerance = 1e-10)
    ## the result combines with other columns of the design
    expect_equal(
        rows(quadratic_diagonal(R2, Vs$indefinite) + R2 %*% rep(1, p)),
        ref$indefinite + unname(rowSums(X2)),
        tolerance = 1e-10
    )
    ## variables of very different sizes: the eigenvectors of V itself lose
    ## the small variances
    set.seed(1)
    n <- 200
    u <- data.frame(id = seq_len(n), z = rnorm(n), x = rnorm(n), big = exp(rnorm(n) + 27), rate = runif(n, 0, 1e-4))
    u$sec <- 1.7e9 + sample(1e6, n, TRUE)
    DBI::dbWriteTable(con, "u", u)
    for (f in c(~ z + x, ~ big + rate, ~ big + I(big^2) + rate, ~ sec + z)) {
        X <- model.matrix(f, u)
        Ri <- backsolve(qr.R(qr(X, tol = 1e-14)), diag(ncol(X)))
        h <- unname(rowSums((X %*% Ri)^2))
        Ru <- design_matrix(f, con, table = "u")
        expect_equal(rows(quadratic_diagonal(Ru, tcrossprod(Ri))), h, tolerance = 1e-6, info = deparse(f))
        ## the same units, for a variable that a fit dropped (zeros) and for a
        ## matrix that is neither symmetric nor a covariance matrix
        unit <- 1 / sqrt(colMeans(X^2))
        A <- matrix(rnorm(length(unit)^2), length(unit)) * tcrossprod(unit)
        Z <- tcrossprod(unit) * (1 + diag(length(unit)))
        Z[2, ] <- Z[, 2] <- 0
        for (Vu in list(Z, A, A - diag(diag(A)))) {
            expect_true(max(abs(rows(quadratic_diagonal(Ru, Vu)) - rowSums((X %*% Vu) * X)) /
                                rowSums((abs(X) %*% abs(Vu)) * abs(X))) < 1e-13, info = deparse(f))
        }
    }
    ## near the limits of double precision, with a zero diagonal, and zero
    for (Vl in list(matrix(1e300, 2, 2), matrix(c(0, 1, 1, 0), 2), matrix(c(1e-320, 1, 1, 2), 2), matrix(0, 2, 2))) {
        expect_equal(rows(quadratic_diagonal(R, Vl)), rowSums((model.matrix(~x, d) %*% Vl) * model.matrix(~x, d)),
                     check.attributes = FALSE)
    }
    test_con_done(con)
}
