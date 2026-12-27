if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(503)
n <- 24011L
d <- data.frame(x = rnorm(n), z = rnorm(n), f = gl(7, 3, n), g = gl(5, 8, n))
y <- rnorm(n)
off <- runif(n)
w <- runif(n)
K <- row_kernel("gaussian", y, w)
fields <- c("quadratic", "eta", "gradient", "info", "diagonal", "curvature", "scores", "value")
callback <- function(eta, rows, order, q) {
    r <- eta - y[rows] + q
    list(gradient = r, hessian = w[rows], value = sum(r))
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
    z <- design_eval(P, b, callback, offset = off, outputs = fields, by = d$g, quadratic = V)
    expect_identical(names(z), fields)
    expect_equal(z$quadratic, unname(q))
    expect_equal(as.vector(z$eta), as.vector(eta))
    expect_equal(z$value, sum(r))
    expect_equal(as.vector(z$gradient), as.vector(crossprod(M, r)))
    expect_equal(unname(z$info), unname(crossprod(M, w * M)))
    expect_equal(z$curvature, w)
    expect_equal(unname(z$scores), unname(rowsum(M * r, d$g, reorder = FALSE)))
    a <- design_eval(P, b, callback, outputs = "gradient", quadratic = V)
    expect_identical(names(a), "gradient")
    expect_equal(as.vector(a$gradient), as.vector(crossprod(M, r - off)))
    for (outputs in list("quadratic", c("gradient", "diagonal", "quadratic"),
                         c("info", "quadratic"), c("quadratic", "curvature"))) {
        z <- design_eval(P, b, K, outputs = outputs, quadratic = V)
        expect_equal(z$quadratic, unname(q))
        if (length(outputs) > 1) {
            ref <- design_eval(P, b, K, outputs = setdiff(outputs, "quadratic"))
            expect_equal(z[names(ref)], ref)
        }
    }
}
options(old)
X <- matrix(1, n, 2)
expect_equal(design_eval(X, c(0, 1), K, outputs = "quadratic",
                         quadratic = matrix(1L, 2, 2))$quadratic, rep(4, n))
expect_error(design_eval(X, c(0, 1), K, outputs = "quadratic"))
expect_error(design_eval(X, c(0, 1), K, quadratic = diag(2)))
expect_error(design_eval(X, c(0, 1), callback, quadratic = diag(3)))
expect_error(design_eval(X, c(0, 1), callback, quadratic = diag(c(Inf, 1))))
