if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
gram_diagonal <- XtX:::gram_diagonal
quadratic_diagonal <- XtX:::quadratic_diagonal

# Logistic value, gradient and curvature agree with dense calculations
# across design layouts and thread counts.
set.seed(551)
n <- 5003L
d <- as.data.frame(matrix(rnorm(n * 24) / 4, n))
names(d) <- paste0("x", 1:24)
d$f <- factor(sample(3L, n, TRUE))
d$g <- factor(sample(12L, n, TRUE))
d$h <- factor(sample(60L, n, TRUE))
many <- paste(names(d)[1:24], collapse = " + ")
y <- as.numeric(rbinom(n, 1L, .4))
w <- runif(n)
w[sample(n, 50L)] <- 0
off <- rnorm(n) / 4
s <- runif(n, .5, 2)
v <- rnorm(n)
by <- sample(40L, n, TRUE)
f <- function(z, ...) design_matrix(as.formula(paste("~", z)), d, ...)
D <- f("x1 + f + g + h")
designs <- list(f("x1"), f("x1 + x2 + x3"), f(many), f("f"), f("x1 + g"), f("x1 * g"), f("0 + g"), D,
                f(paste(many, "+ f + g")), f("(x1 + x2) * g"), f("x1 * (f + g)"), f("x1:f + x2:g"), f("x2 + f * g"),
                f("x1 * x2 * f"), f("x1 * x2 + x3"), f(paste(many, "+ f * g")), f("x1 + f:g + x1:x2:g"), f("poly(x1, 3) + g"),
                f("f * x1 + g", contrasts.arg = list(f = "contr.poly")),
                f("x1 + f", contrasts.arg = list(f = "contr.sum")),
                D * s, D[, c(1L, 3L, 6L, 21L)], D * s - D, as.matrix(D))
old <- options(xtx.threads = 1)
old_chunk <- XtX:::xtx_min_chunk_rows(64)
for (threads in c(1L, 4L)) {
    options(xtx.threads = threads)
    for (i in seq_along(designs)) {
        x <- designs[[i]]
        X <- as.matrix(x)
        p <- ncol(X)
        b <- rnorm(p) / 10
        V <- crossprod(matrix(rnorm(p * p), p)) / p
        eta <- as.vector(X %*% b) + off
        mu <- plogis(eta)
        d1 <- w * (mu - y)
        d2 <- w * mu * (1 - mu)
        H <- crossprod(X, d2 * X)
        ref <- list(value = sum(w * (log1p(exp(eta)) - y * eta)), gradient = crossprod(X, d1),
                    hessian = H, scores = rowsum(X * d1, by), diag_hessian = diag(H),
                    xtwx = crossprod(X, v * X), xty = crossprod(X, y), diag_xvxt = unname(rowSums((X %*% V) * X)))
        ans <- design_fuse({
            e <- x %*% b + off
            m <- plogis(e)
            g <- w * (m - y)
            h <- w * m * (1 - m)
            H <- if (is.matrix(x)) crossprod(x, as.vector(h) * x) else crossprod(x, weights = h)
            list(value = sum(w * (log1p(exp(e)) - y * e)), gradient = crossprod(x, g),
                 hessian = H, scores = design_statistic(x, "sum", by = by, weights = g),
                 diag_hessian = gram_diagonal(x, h), xtwx = crossprod(x, v * x),
                 xty = crossprod(x, y), diag_xvxt = quadratic_diagonal(x, V))
        })
        expect_equal(ans, ref, tolerance = 1e-10, info = paste(i, threads))
        step <- design_fuse({
            e <- x %*% b + off
            m <- plogis(e)
            list(value = sum(w * (log1p(exp(e)) - y * e)), gradient = crossprod(x, w * (m - y)))
        })
        expect_equal(step, ref[1:2], tolerance = 1e-10, info = paste(i, threads))
    }
}
XtX:::xtx_min_chunk_rows(old_chunk)
options(old)

# Grouped scores retain the same labels and ordering as rowsum, even
# when a level appears only at the end or a factor level is unused.
b <- rep(.1, ncol(D))
X <- as.matrix(D)
residual <- as.vector(X %*% b) - y
for (by in list(sample(c(5L, -3L, 9L), n, TRUE), sample(c(.5, 0, 1e9), n, TRUE),
                sample(c("b", "a", "\u00e9"), n, TRUE), factor(sample(c("b", "a"), n, TRUE), levels = c("z", "b", "a")),
                sample(c(TRUE, FALSE), n, TRUE), as.Date("2020-01-01") + sample(0:3, n, TRUE),
                c(rep(2, n - 2L), 1, 3))) {
    out <- design_fuse({
        r <- D %*% b - y
        list(gradient = crossprod(D, r), scores = design_statistic(D, "sum", by = by, weights = r))
    })
    expect_equal(out$scores, rowsum(X * residual, by))
    expect_equal(colSums(out$scores), drop(out$gradient))
}

# Values too large to regroup products.
d <- data.frame(x = rnorm(300), z = rnorm(300) * 1e60, f = gl(3, 1, 300))
y <- rnorm(300)
D <- design_matrix(~ x + z + f, d)
X <- as.matrix(D)
b <- c(.1, .2, .3e-60, .4, .5)
expect_equal(design_fuse({list(gradient = crossprod(D, D %*% b - y), hessian = crossprod(D))}),
             list(gradient = crossprod(X, X %*% b - y), hessian = crossprod(X)))
for (bad in c(NaN, Inf)) {
    d$x[7] <- bad
    E <- design_matrix(~ x + f, model.frame(~ x + f, d, na.action = na.pass))
    # The column left out is the one with the bad entry.
    expect_true(is.finite(design_fuse({sum((E[, c(1L, 3L)] %*% c(1, 1) - y)^2)})))
}
