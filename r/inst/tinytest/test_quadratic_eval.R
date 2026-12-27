if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(503)
n <- 24011L
d <- data.frame(x = rnorm(n), z = rnorm(n), f = gl(7, 3, n), g = gl(5, 8, n))
y <- rnorm(n)
off <- runif(n)
w <- runif(n)
K <- row_kernel("gaussian", y, w)
fields <- c("diag_xvxt", "eta", "gradient", "hessian", "diag_hessian", "curvature", "scores", "value")
callback <- function(eta, rows, order, q) {
    r <- eta - y[rows] + q
    list(d1 = r, d2 = w[rows], value = sum(r))
}
old <- options(xtx.threads = 2L)
for (x in list(as.matrix(d[1:2]), design_matrix(~ poly(x, 3) + z, d),
               design_matrix(~ f * x, d), design_matrix(~ f + g + z, d),
               design_matrix(~ f * g, d))) {
    P <- design_prepare(x)
    M <- as.matrix(x)
    p <- ncol(M)
    V <- matrix(rnorm(p^2), p)
    b <- rnorm(p)
    q <- rowSums((M %*% V) * M)
    eta <- drop(M %*% b) + off
    r <- eta - y + q
    z <- design_products(P, b, callback, offset = off, outputs = fields, by = d$g, V = V)
    expect_identical(names(z), fields)
    expect_equal(z$diag_xvxt, unname(q))
    expect_equal(as.vector(z$eta), as.vector(eta))
    expect_equal(z$value, sum(r))
    expect_equal(as.vector(z$gradient), as.vector(crossprod(M, r)))
    expect_equal(unname(z$hessian), unname(crossprod(M, w * M)))
    expect_equal(z$curvature, w)
    expect_equal(unname(z$scores), unname(rowsum(M * r, d$g, reorder = FALSE)))
    a <- design_products(P, b, callback, outputs = "gradient", V = V)
    expect_identical(names(a), "gradient")
    expect_equal(as.vector(a$gradient), as.vector(crossprod(M, r - off)))
    for (outputs in list("diag_xvxt", c("gradient", "diag_hessian", "diag_xvxt"),
                         c("hessian", "diag_xvxt"), c("diag_xvxt", "curvature"))) {
        z <- if (length(outputs) == 1L) design_products(P, outputs = outputs, V = V) else
            design_products(P, b, K, outputs = outputs, V = V)
        expect_equal(z$diag_xvxt, unname(q))
        if (length(outputs) > 1) {
            ref <- design_products(P, b, K, outputs = setdiff(outputs, "diag_xvxt"))
            expect_equal(z[names(ref)], ref)
        }
    }
}
options(old)
X <- matrix(1, n, 2)
expect_equal(design_products(X, outputs = "diag_xvxt",
                         V = matrix(1L, 2, 2))$diag_xvxt, rep(4, n))
expect_error(design_products(X, outputs = "diag_xvxt"))
expect_error(design_products(X, c(0, 1), K, outputs = "value", V = diag(2)))
expect_error(design_products(X, c(0, 1), callback, outputs = "value", V = diag(3)))
expect_error(design_products(X, c(0, 1), callback, outputs = "value", V = diag(c(Inf, 1))))
