## The tests that run on CRAN: every exported function once, in memory and
## on one thread, against base R (test_exports.R checks that none is missing).
## tests/tinytest.R runs this file only, unless R_NOT_CRAN (or NOT_CRAN) is
## "true" or XTX_TESTS is set (see helpers.R for the tiers).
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
blocks <- design_blocks(list(
    list(names = "(Intercept)"),
    list(names = "x", values = list(d$x)),
    list(names = c("fb", "fc", "fd"), codes = d$f, positions = 2:4)
), n = n)
expect_equal(crossprod(blocks), crossprod(model.matrix(~ x + f, d)))

## the matrix: that of model.matrix(), bit for bit
expect_identical(as.matrix(D), X)
expect_identical(design_matrix(fo, d, output = "matrix"), X)
expect_identical(dim(D), dim(X))
expect_identical(colnames(D), colnames(X))
ca <- list(f = "contr.sum")
expect_identical(as.matrix(design_matrix(fo, d, contrasts.arg = ca)), model.matrix(fo, d, contrasts.arg = ca))
## from a fitted model, and on new data
expect_identical(as.matrix(design_matrix(fit)), model.matrix(fit))
expect_identical(design_parts(fit)$xlevels, fit$xlevels)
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
expect_equal(unname(rowSums(D)), unname(rowSums(X)))
expect_equal(unname(rowMeans(D)), unname(rowMeans(X)))
expect_equal(as.matrix(as(D, "CsparseMatrix")), X, check.attributes = FALSE)
expect_equal(as.matrix(D[1:5, ]), X[1:5, ], check.attributes = FALSE)

## least squares from the QR decomposition
q <- qr(D)
expect_equal(qr.coef(q, d$y), coef(fit))
expect_equal(qr.fitted(q, d$y), unname(fitted(fit)))
expect_equal(qr.resid(q, d$y), unname(resid(fit)))
expect_equal(solve(q, d$y), coef(fit))
Q <- qr.Q(q)
expect_equal(crossprod(Q), diag(ncol(X)))
expect_equal(as.vector(qr.qty(q, d$y)), as.vector(crossprod(Q, d$y)))
expect_equal(as.vector(qr.qy(q, b)), as.vector(Q %*% b))
expect_equal(as.vector(Q %*% crossprod(Q, d$y)), unname(fitted(fit)))

m <- list(xtx = crossprod(D), xty = crossprod(D, d$y), yty = crossprod(d$y))
expect_equal(m$xtx, crossprod(X))
expect_equal(m$xty[, 1], crossprod(X, d$y)[, 1])
expect_equal(as.numeric(m$yty), sum(d$y^2))

## the diagonals of X'WX and X V X'
expect_equal(gram_diagonal(D, w), diag(crossprod(X, w * X)))
expect_equal(gram_operator(D, w)$mult(b), drop(crossprod(X, w * drop(X %*% b))))
batches <- design_matrix(~ x, function(i) d, n_chunks = 1L, prototype = d)
expect_equal(design_reduce(batches, nrow), nrow(d))
V <- crossprod(matrix(rnorm(ncol(X)^2), ncol(X)))
expect_equal(quadratic_diagonal(D, V), unname(rowSums((X %*% V) * X)))
expect_equal(crossprod(design_sweep(D, colMeans(X))), crossprod(sweep(X, 2L, colMeans(X))))
parts <- design_matrices(fo, d, weights = z)
expect_equal(as.matrix(parts$x), X, check.attributes = FALSE)
expect_identical(unname(parts$y), d$y)
expect_identical(parts$weights, d$z)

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

zero <- numeric(ncol(D))
a <- local({
    e <- D %*% zero - d$y
    list(value = sum(e^2) / 2, gradient = crossprod(D, e))
})
expect_equal(a$value, sum(d$y^2) / 2)
expect_equal(a$gradient, crossprod(X, -d$y))

compact <- design_reduce(matrix(c(1, 2, 1), 3), y = 1:3, compress = TRUE)
expect_equal(compact$sums$y, c(4, 2))

expect_equal(gram_operator(D, rhs = w)$transpose, drop(crossprod(X, w)))
expect_equal(gram_operator(D, w)$mult(rep(1, ncol(X))), drop(crossprod(X, w * rowSums(X))))
products <- function(X, y) list(score = crossprod(X, y))
bind <- design_compile(products, fixed = "y", coefficients = NULL)
step <- design_prepare(products, D, fixed = list(y = d$y), coefficients = NULL)
expect_equal(step()$score, as.numeric(crossprod(X, d$y)))
expect_equal(bind(D, list(y = d$y))(), step())
owned <- design_own(D, fixed = list(y = d$y))
expect_equal(bind(owned)(), step())
expect_identical(design_explain(step)$reductions, c(score = "transpose"))
expect_error(design_cells(D), "DuckDB")
options(op)
