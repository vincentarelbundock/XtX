if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

# design_products() with a row_kernel(): the pass over blocks of rows gives the
# numbers of one call per product, whatever the layout. More rows than two
# blocks, a part of a block left over.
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
all_outputs <- c("value", "gradient", "hessian", "scores", "curvature", "diag_hessian", "eta", "xb", "xtwx", "xty", "diag_xvxt")
sets <- list(all_outputs, all_outputs[1:3], all_outputs[1:2], "value", "hessian", c("hessian", "scores"),
             c("gradient", "curvature"), "scores", c("gradient", "hessian", "diag_xvxt"))
old <- options(xtx.threads = 1)
old_chunk <- XtX:::xtx_min_chunk_rows(64)
for (threads in c(1L, 4L)) {
    options(xtx.threads = threads)
    for (kind in c("gaussian", "logit", "poisson", "huber")) for (i in seq_along(designs)) {
        x <- designs[[i]]
        X <- as.matrix(x)
        p <- ncol(X)
        b <- rnorm(p) / 10
        V <- crossprod(matrix(rnorm(p * p), p)) / p
        K <- if (kind == "huber") row_kernel(kind, y, w, delta = .7) else row_kernel(kind, y, w)
        eta <- as.vector(X %*% b) + off
        z <- K(eta)
        H <- crossprod(X, z$hessian * X)
        S <- rowsum(X * z$gradient, by, reorder = FALSE)
        ref <- list(value = z$value, gradient = drop(crossprod(X, z$gradient)), hessian = H, scores = S,
                    curvature = z$hessian, diag_hessian = diag(H), eta = eta, xb = eta - off,
                    xtwx = crossprod(X, v * X), xty = crossprod(X, y), diag_xvxt = unname(rowSums((X %*% V) * X)))
        for (o in sets) {
            use <- function(value, ...) if (any(c(...) %in% o)) value
            ans <- design_products(x, b, K, y = use(y, "xty"), w = use(v, "xtwx"), V = use(V, "diag_xvxt"),
                                   offset = off, by = use(by, "scores"), outputs = o)
            expect_equal(ans, ref[o], tolerance = 1e-10, info = paste(kind, i, threads, paste(o, collapse = " ")))
        }
    }
}
XtX:::xtx_min_chunk_rows(old_chunk)
options(old)

# The labels of the scores are in order of appearance for every kind of `by`.
K <- row_kernel("gaussian", y)
b <- rep(.1, ncol(D))
g <- K(as.vector(D %*% b))$gradient
late <- c(rep(2, n - 2L), 1, 3) # (levels that the first rows do not show)
for (by in list(sample(c(5L, -3L, 9L), n, TRUE), sample(c(.5, 0, 1e9), n, TRUE), sample(c("b", "a", "\u00e9"), n, TRUE),
                factor(sample(c("b", "a"), n, TRUE), levels = c("z", "b", "a")), sample(c(TRUE, FALSE), n, TRUE),
                as.Date("2020-01-01") + sample(0:3, n, TRUE), late)) {
    ref <- rowsum(as.matrix(D) * g, match(by, unique(by)))
    rownames(ref) <- as.character(unique(by))
    expect_equal(design_products(D, b, K, by = by, outputs = "scores")$scores, ref)
    expect_equal(design_products(D, b, K, by = by, outputs = c("hessian", "scores"))$scores, ref)
}

# Values too large to regroup products, and values that are not finite.
d <- data.frame(x = rnorm(300), z = rnorm(300) * 1e60, f = gl(3, 1, 300))
y <- rnorm(300)
K <- row_kernel("gaussian", y)
D <- design_matrix(~ x + z + f, d)
X <- as.matrix(D)
b <- c(.1, .2, .3e-60, .4, .5)
expect_equal(design_products(D, b, K, outputs = c("gradient", "hessian")),
             list(gradient = drop(crossprod(X, X %*% b - y)), hessian = crossprod(X)))
for (bad in c(NaN, Inf)) {
    d$x[7] <- bad
    E <- design_matrix(~ x + f, model.frame(~ x + f, d, na.action = na.pass))
    for (x in list(E, E * 2, E[, 1:2], as.matrix(E)))
        expect_error(design_products(x, rep(1, ncol(x)), K, outputs = "value"), "finite design")
    # (the column left out is the one with the bad entry)
    expect_true(is.finite(design_products(E[, c(1L, 3L)], c(1, 1), K, outputs = "value")$value))
}
