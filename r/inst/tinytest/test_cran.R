## The tests that run on CRAN: every exported function once, in memory and
## on one thread, against base R. Every other test file starts with
##   if (!at_home()) exit_file("at home only: not run on CRAN")
## and tests/tinytest.R runs the files at home only when R_NOT_CRAN (or
## NOT_CRAN) is "true" or XTX_TESTS is set (see helpers.R for the tiers).
library(XtX)
op <- options(xtx.threads = 1L)

set.seed(1)
n <- 200
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n),
    f = factor(sample(letters[1:4], n, TRUE)),
    g = sample(c("u", "v", "w"), n, TRUE)
)
fo <- y ~ x * f + poly(z, 2) + g
D <- design_matrix(fo, d)
X <- model.matrix(fo, d)
fit <- lm(fo, d)

## the matrix: that of model.matrix(), bit for bit
expect_identical(as.matrix(D), X)
expect_identical(design_matrix(fo, d, output = "matrix"), X)
expect_identical(dim(D), dim(X))
expect_identical(colnames(D), colnames(X))
ca <- list(f = "contr.sum")
expect_identical(as.matrix(design_matrix(fo, d, contrasts.arg = ca)), model.matrix(fo, d, contrasts.arg = ca))
## from a fitted model, and on new data
expect_identical(as.matrix(design_matrix(fit)), model.matrix(fit))
nd <- d[1:7, ]
expect_identical(
    as.matrix(design_matrix(fit, newdata = nd)),
    model.matrix(delete.response(terms(fit)), nd, xlev = fit$xlevels)
)

## products with the design: those of the dense matrix, up to rounding
b <- rnorm(ncol(X))
w <- runif(n)
expect_equal(as.vector(D %*% b), as.vector(X %*% b))
expect_equal(as.vector(t(D) %*% w), as.vector(t(X) %*% w))
expect_equal(crossprod(D), crossprod(X))
expect_equal(crossprod(D, d$y), crossprod(X, d$y))
expect_equal(crossprod(D, weights = w), crossprod(X, w * X))
expect_equal(colSums(D), colSums(X))
expect_equal(colMeans(D), colMeans(X))
expect_equal(as.matrix(D[1:5, ]), X[1:5, ], check.attributes = FALSE)

## least squares from the QR decomposition
q <- qr(D)
expect_equal(qr.coef(q, d$y), coef(fit))
expect_equal(qr.fitted(q, d$y), unname(fitted(fit)))
expect_equal(qr.resid(q, d$y), unname(resid(fit)))
expect_equal(solve(q, d$y), coef(fit))

m <- design_products(D, y = with(D, y), outputs = c("xtx", "xty", "yty"))
expect_equal(m$xtx, crossprod(X))
expect_equal(m$xty[, 1], crossprod(X, d$y)[, 1])
expect_equal(as.numeric(m$yty), sum(d$y^2))

## the diagonals of X'WX and X V X'
expect_equal(design_products(D, w = w, outputs = "diag_xtwx"), list(diag_xtwx = diag(crossprod(X, w * X))))
expect_equal(design_fuse(a = crossprod(D), b = sum(d$y)), list(a = crossprod(D), b = sum(d$y)))
expect_equal(gram_operator(D, w)$mult(b), drop(crossprod(X, w * drop(X %*% b))))
batches <- design_matrix(~ x, function(i) d, n_chunks = 1L, prototype = d)
expect_equal(design_reduce(batches, nrow), nrow(d))
V <- crossprod(matrix(rnorm(ncol(X)^2), ncol(X)))
expect_equal(design_products(D, V = V, outputs = "diag_xvxt"), list(diag_xvxt = unname(rowSums((X %*% V) * X))))

## design_finite()
expect_true(design_finite(D))
d2 <- d
d2$x[3] <- Inf
expect_false(design_finite(design_matrix(fo, d2)))

## design_groups() and design_statistic()
gr <- design_groups(D, d["g"])
expect_equal(design_statistic(D), colSums(X))
expect_equal(design_statistic(D, "sum", by = gr), rowsum(X, d$g))
expect_equal(design_statistic(D, "mean", by = d$g), rowsum(X, d$g) / as.vector(table(d$g)), check.attributes = FALSE)
expect_equal(
    design_statistic(D, "mean", by = gr, weights = w),
    rowsum(w * X, d$g) / as.vector(rowsum(w, d$g)),
    check.attributes = FALSE
)

a <- design_products(design_matrix(~ x, d), c(0, 1), function(e, rows, order) {
    list(value = sum(e^2)/2, d1 = e, d2 = rep(1, length(e)))
}, outputs = "hessian")
expect_equal(a$hessian, crossprod(model.matrix(~ x, d)))

compact <- design_reduce(matrix(c(1, 2, 1), 3), y = 1:3, compress = TRUE)
expect_equal(compact$sums$y, c(4, 2))

P <- design_prepare(D)
expect_equal(design_products(P, y = w, outputs = "xty")$xty[, 1L], drop(crossprod(X, w)))
expect_equal(gram_operator(P, w)$mult(rep(1, ncol(X))), drop(crossprod(X, w * rowSums(X))))
options(op)

K <- row_kernel("gaussian", d$y)
expect_equal(K(numeric(n))$value, sum(d$y^2)/2)

expect_equal(design_fuse({A <- crossprod(D); design_compute(A)}), crossprod(D))
expect_true(is.data.frame(design_fuse({design_explain(crossprod(D))})))
