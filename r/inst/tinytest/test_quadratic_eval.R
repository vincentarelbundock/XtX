if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
quadratic_diagonal <- XtX:::quadratic_diagonal
set.seed(503)
n <- 24011L
d <- data.frame(x = rnorm(n), z = rnorm(n), f = gl(7, 3, n), g = gl(5, 8, n))
y <- rnorm(n)
off <- runif(n)
w <- runif(n)
old <- options(xtx.threads = 2L)
for (x in list(as.matrix(d[1:2]), design_matrix(~ poly(x, 3) + z, d),
               design_matrix(~ f * x, d), design_matrix(~ f + g + z, d),
               design_matrix(~ f * g, d))) {
    M <- as.matrix(x)
    p <- ncol(M)
    V <- matrix(rnorm(p^2), p)
    b <- rnorm(p)
    q <- rowSums((M %*% V) * M)
    eta <- drop(M %*% b) + off
    r <- eta - y + q
    z <- design_fuse({
        quad <- quadratic_diagonal(x, V)
        pred <- x %*% b + off
        residual <- pred - y + quad
        list(diag_xvxt = quad, eta = pred, gradient = crossprod(x, residual),
             hessian = crossprod(x, w * x), value = sum(residual),
             scores = design_statistic(x, "sum", by = d$g, weights = residual))
    })
    expect_equal(z$diag_xvxt, unname(q))
    expect_equal(as.vector(z$eta), as.vector(eta))
    expect_equal(z$value, sum(r))
    expect_equal(as.vector(z$gradient), as.vector(crossprod(M, r)))
    expect_equal(unname(z$hessian), unname(crossprod(M, w * M)))
    expect_equal(unname(z$scores), unname(rowsum(M * r, d$g)))
}
options(old)
X <- matrix(1, n, 2)
expect_equal(quadratic_diagonal(X, matrix(1L, 2, 2)), rep(4, n))
expect_error(quadratic_diagonal(X, diag(3)))
expect_error(quadratic_diagonal(X, diag(c(Inf, 1))))

## Force the C tables with and without index maps. A nonsymmetric V checks
## both directions of the gather, including multi-column numeric products
## interleaved with factors and rows at a dropped reference level.
local({
    old <- options(xtx.implicit_contrasts = TRUE, xtx.dedup = FALSE)
    on.exit(options(old))
    tables <- function(x, V) XtX:::xtx_struct_quad(XtX:::xtx_struct_single(XtX:::as_jac(x))$design, V)
    rows <- c(1L, 12L, 1L, 202L, 13L)
    for (fo in list(~ 0 + f:g, ~ f * g * poly(x, 2) + z)) {
        options(xtx.implicit_contrasts = TRUE)
        mapped <- design_matrix(fo, d)
        options(xtx.implicit_contrasts = FALSE)
        explicit <- design_matrix(fo, d)
        M <- as.matrix(mapped)
        V <- matrix(rnorm(ncol(M)^2), ncol(M))
        q <- tables(mapped, V)
        expect_equal(q, unname(rowSums((M %*% V) * M)))
        expect_identical(q, tables(explicit, V))
        expect_equal(q[rows], tables(mapped[rows, ], V))
    }
})
