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
eta <- drop(M %*% b) + off
G <- crossprod(M, w * M)
signed <- w
signed[n] <- -1
signed[1] <- -2
H <- crossprod(M, signed * M)
old <- options(xtx.threads = 1L)
for (x in list(D, M)) {
    P <- XtX:::xtx_execution_plan(x)
    before <- length(serialize(P, NULL))
    first <- design_fuse({
        predictor <- x %*% b + off
        list(gradient = crossprod(x, w * (predictor - y)), hessian = crossprod(x, w * x), eta = predictor)
    })
    expect_equal(gram_operator(P, w)$mult(b), drop(G %*% b))
    expect_equal(unname(first$hessian), unname(G))
    if (is.matrix(x)) expect_equal(first$hessian, t(first$hessian)) else
        expect_identical(first$hessian, t(first$hessian))
    expect_equal(as.vector(first$eta), as.vector(eta))
    expect_equal(as.vector(first$gradient), as.vector(crossprod(M, w * (eta - y))))
    expect_true(length(serialize(P, NULL)) < before + length(b) * n)
    saved <- unserialize(serialize(P, NULL))
    for (threads in c(1L, 2L, 1L)) {
        options(xtx.threads = threads)
        expect_equal(gram_operator(saved, signed)$mult(b), drop(H %*% b))
        expect_equal(gram_operator(saved, w)$mult(-b), drop(G %*% -b))
        expect_equal(gram_operator(saved, w)$mult(b), drop(G %*% b))
    }
}
options(old)
