if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

set.seed(910)
n <- 17531L
d <- data.frame(x = rnorm(n), f = gl(4, 3, n), g = gl(3, 7, n))
Y <- cbind(first = rnorm(n), second = runif(n))
w <- rnorm(n)
w[1:30] <- 0
off <- runif(n)
by <- sample(letters[1:6], n, TRUE)
# Deliberately use unrelated data and weights for the objective.
K <- row_kernel("gaussian", d$x, abs(w))
D <- design_matrix(~ x + f + g, d)
for (x in list(as.matrix(D), design_matrix(~ x, d), design_matrix(~ f*x, d), D,
               design_matrix(~ f*g, d), D[, 1:3], w * D)) {
    X <- as.matrix(x)
    P <- design_prepare(x)
    p <- ncol(X)
    b <- rnorm(p)
    V <- matrix(rnorm(p*p), p)
    xb <- as.vector(X %*% b)
    eta <- xb + off
    q <- unname(rowSums((X %*% V) * X))
    z <- K(eta)
    ref <- list(ytwy = crossprod(Y, w*Y), xtx = crossprod(X), xtwy = crossprod(X, w*Y),
                xty = crossprod(X, Y), yty = crossprod(Y), xtwx = crossprod(X, w*X),
                diag_xtwx = diag(crossprod(X, w*X)), diag_xtx = diag(crossprod(X)),
                xb = xb, diag_xvxt = q, eta = eta)
    ans <- design_products(P, b, y = Y, w = w, V = V, offset = off, outputs = names(ref))
    expect_identical(names(ans), names(ref))
    expect_equal(ans, ref)
    expect_equal(design_products(P, b, V = V, offset = off, outputs = c("eta", "diag_xvxt")),
                 ref[c("eta", "diag_xvxt")])
    # Request the diagonals without allocating either Gram.
    keys <- c("xty", "diag_xtx", "diag_xtwx", "xtwy", "yty", "ytwy")
    expect_equal(design_products(P, y = Y, w = w, outputs = keys), ref[keys])
    expect_equal(design_products(P, y = Y, w = w, outputs = c("xtwx", "xtwy")), ref[c("xtwx", "xtwy")])
    expect_equal(design_products(P, y = Y[,1L], w = w, outputs = c("xtwx", "xtwy"))$xtwy[,1L],
                 ref$xtwy[,1L])
    expect_equal(design_products(P, y = Y[,1L], outputs = c("xtx", "xty"))$xty[,1L],
                 ref$xty[,1L])
    ref <- c(ref, list(scores = rowsum(X*z$gradient, by, reorder = FALSE),
                       gradient = drop(crossprod(X, z$gradient)), value = z$value,
                       hessian = crossprod(X, z$hessian * X), curvature = z$hessian))
    ans <- design_products(P, b, K, y = Y, w = w, V = V, offset = off, by = by, outputs = names(ref))
    expect_equal(ans, ref)
    seen <- integer(n)
    loss <- function(eta, rows, order) {
        seen[rows] <<- seen[rows] + 1L
        stopifnot(order == 2L)
        e <- eta - d$x[rows]
        list(value = sum(abs(w[rows])*e^2)/2, d1 = abs(w[rows])*e, d2 = abs(w[rows]))
    }
    ans <- design_products(P, b, loss, y = Y, w = w, V = V, offset = off, by = by, outputs = names(ref))
    expect_identical(seen, rep(1L, n))
    expect_equal(ans, ref)
}

X <- matrix(as.double(1:6), 3, 2)
b <- c(1, -1)
y <- 1:3
expect_identical(names(formals(design_products)), c("x", "b", "loss", "...", "y", "w", "V", "offset", "by", "outputs"))
expect_identical(dim(design_products(X, y = y, outputs = "xty")$xty), c(2L, 1L))
expect_identical(dim(design_products(X, y = y, outputs = "yty")$yty), c(1L, 1L))
expect_identical(design_products(X, b, outputs = "eta"), list(eta = as.vector(X %*% b)))
expect_error(design_products(X))
expect_error(design_products(X, NULL, NULL, y, outputs = "xty"))
expect_error(design_products(X, unknown = 42, outputs = "xtx"))
for (keys in list(NULL, NA_character_, character(), "info", "tss", "transpose", c("xty","xty")))
    expect_error(design_products(X, outputs = keys))
for (arg in list(list(b = b), list(y = y), list(w = y), list(by = y), list(V = diag(2)),
                 list(offset = y), list(loss = K)))
    expect_error(do.call(design_products, c(list(X, outputs = "xtx"), arg)), "Unused")
for (key in c("xb", "eta", "xtwx", "diag_xtwx", "xty", "yty", "xtwy", "ytwy", "diag_xvxt",
              "gradient", "value", "hessian", "scores"))
    expect_error(design_products(X, outputs = key), "Missing")
expect_error(design_products(X, y = y, outputs = "xtwy"), "w")
expect_error(design_products(X, b, offset = y, outputs = "xb"), "offset")
expect_error(design_products(X, b, function(...) list(gradient = y), outputs = "gradient"))
expect_error(design_products(X, b, function(...) list(d2 = NA), outputs = "hessian"))
expect_error(design_products(X, y = y, w = c(1, Inf, 1), outputs = "xtwy"))
expect_error(design_products(X, b, K, outputs = "hessian"))
expect_equal(design_products(X, b, function(e, rows, order) {
    stopifnot(order == 0L)
    list(value = sum(e))
}, y = y, outputs = c("value", "xty"))$value, sum(X %*% b))

# The structured kernel's range check also guards the two-equation path.
D <- design_matrix(~ x + f, d)
X <- as.matrix(D)
for (bad in c(NA, NaN, Inf, -Inf)) {
    expect_error(design_products(D, y = replace(d$x, 4, bad), outputs = c("xtx", "xty")))
    expect_error(design_products(D, y = Y, w = replace(w, 4, bad), outputs = c("xtwx", "xtwy")))
}
expect_error(design_products(D, y = d$x, w = matrix(w), outputs = c("xtwx", "xtwy")))
expect_error(design_products(D, y = Y[-1, ], outputs = c("xtx", "xty")))
expect_error(design_products(D, y = Y[, integer()], outputs = c("xtx", "xty")))
expect_equal(design_products(D, y = Y, outputs = c("yty", "xtx", "xty")),
             list(yty = crossprod(Y), xtx = crossprod(X), xty = crossprod(X, Y)))
expect_equal(design_products(D, y = Y, w = w, outputs = c("xtwx", "ytwy", "xtwy")),
             list(xtwx = crossprod(X, w*X), ytwy = crossprod(Y, w*Y), xtwy = crossprod(X, w*Y)))
expect_equal(design_products(D, y = d$x, w = w, outputs = c("xtwy", "diag_xtwx", "xtwx"))$diag_xtwx,
             diag(crossprod(X, w*X)))

# The covariance may be nonsymmetric. Reuse the same design across
# changing coefficient vectors and check the original predictor order.
local({
    old <- options(xtx.threads = 2L)
    on.exit(options(old))
    for (A in list(D, as.matrix(D), design_matrix(~ x*f, d), design_matrix(~ f*g, d),
                   design_matrix(~ x + g, d, contrasts.arg = list(g = "contr.sum")),
                   design_matrix(~ x + I(x^2), d), D*w, D[, c(3, 1, 3)], D[, 1:3], design_matrix(~ x + I(x^2), d)[, 1:2], D + 2*D)) {
        P <- design_prepare(A)
        X <- as.matrix(A)
        p <- ncol(X)
        V <- matrix(rnorm(p*p), p)
        for (z in list(A, P)) {
            b <- rnorm(p)
            a <- design_products(z, b, V = V, offset = off, outputs = c("diag_xvxt", "xb", "eta"))
            expect_equal(a$xb, as.vector(X %*% b))
            expect_equal(a$eta, as.vector(X %*% b) + off)
            expect_equal(a$diag_xvxt, unname(rowSums((X %*% V) * X)))
        }
    }
    d <- data.frame(x = c(1, 1), f = factor(c("a", "b")))
    for (f in list(~ f*x, ~ x*f)) {
        A <- design_matrix(f, d)
        b <- c(1e16, -1e16, 1, 0)
        expect_identical(design_products(A, b, V = diag(4), outputs = c("xb", "diag_xvxt"))$xb,
                         as.vector(A %*% b))
    }
    bad <- design_matrix(~ x, data.frame(x = c(1, Inf)))
    expect_error(design_products(bad, c(0, 1), V = diag(2), outputs = c("xb", "diag_xvxt")))
})
