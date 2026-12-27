if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(921)
n <- 12013L
d <- as.data.frame(matrix(rnorm(n * 11L), n))
# A formula keeps its environment. Exclude the test runner and its
# growing set of results from the serialized size of the plan.
D <- design_matrix(reformulate(names(d), env = baseenv()), d)
M <- as.matrix(D)
b <- rnorm(ncol(M))
y <- rnorm(n)
off <- runif(n)
w <- runif(n)
w[seq(1, n, 7)] <- 0
K <- row_kernel("gaussian", y, w)
eta <- drop(M %*% b) + off
G <- crossprod(M, w * M)
signed <- w
signed[n] <- -1
signed[1] <- -2
H <- crossprod(M, signed * M)
old <- options(xtx.threads = 1L)
for (x in list(D, M)) {
    P <- design_prepare(x)
    before <- length(serialize(P, NULL))
    first <- design_products(P, b, K, offset = off, outputs = c("value", "gradient", "hessian", "eta"))
    expect_equal(unname(first$hessian), unname(G))
    expect_identical(first$hessian, t(first$hessian))
    expect_equal(as.vector(first$eta), as.vector(eta))
    expect_equal(as.vector(first$gradient), as.vector(crossprod(M, w * (eta - y))))
    expect_true(length(serialize(P, NULL)) < before + length(b) * n)
    saved <- unserialize(serialize(P, NULL))
    for (threads in c(1L, 2L, 1L)) {
        options(xtx.threads = threads)
        expect_equal(unname(design_products(saved, w = signed, outputs = "xtwx")$xtwx), unname(H))
        expect_equal(unname(design_products(saved, -b, K, outputs = "hessian")$hessian), unname(G))
        expect_equal(unname(design_products(saved, w = w, outputs = "xtwx")$xtwx), unname(G))
    }
    # A callback may evaluate the same plan while the outer panel is live.
    callback <- function(e, rows, order) {
        invisible(design_products(P, -b, K, outputs = "hessian"))
        list(value = sum(e^2), d1 = e, d2 = signed[rows])
    }
    z <- design_products(P, b, callback, outputs = c("gradient", "hessian"))
    expect_equal(unname(z$hessian), unname(H))
    expect_equal(as.vector(z$gradient), as.vector(crossprod(M, M %*% b)))
    expect_equal(unname(first$hessian), unname(G))
}
options(old)
