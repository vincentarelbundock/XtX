if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(332)
n <- 17623L
d <- data.frame(x = rnorm(n), f = factor(sample.int(6L, n, TRUE)))
y <- rbinom(n, 1L, .4)
w <- runif(n)
w[1:3] <- 0
off <- runif(n, -.1, .1)
cluster <- sample.int(17L, n, TRUE)
e <- c(-2, -.75, 0, .75, 2, 1000)
z <- c(1, 0, 1, 0, 1, 0)
a <- c(1, .5, 2, 1, 2, 0)
r <- e - z
layouts <- list(design_matrix(~ x*f, d), design_matrix(~ x, d),
                design_matrix(~ x*f, d, contrasts.arg = list(f = "contr.sum")),
                cbind(intercept = 1, x = d$x))
for (k in 1:4) {
    kind <- c("gaussian", "logit", "poisson", "huber")[[k]]
    bind <- function(y, w) if (k == 4L) row_kernel(kind, y, w, delta = .75) else row_kernel(kind, y, w)
    K <- bind(z, a)
    value <- switch(k, r*r/2, pmax(e, 0) - z*e + log1p(exp(-abs(e))), exp(e) - z*e,
                    ifelse(abs(r) < .75, r*r/2, .75*(abs(r)-.375)))
    g <- switch(k, r, plogis(e)-z, exp(e)-z, pmax(-.75,pmin(.75,r)))
    h <- switch(k, rep(1,6L), dlogis(e), exp(e), as.numeric(abs(r)<.75))
    value[6] <- g[6] <- h[6] <- 0
    expect_equal(K(e), list(value = sum(a*value), gradient = a*g, hessian = a*h))
    expect_equal(unserialize(serialize(K,NULL))(e), K(e))
    if (k <= 3L) {
        family <- list(gaussian, binomial, poisson)[[k]]
        expect_equal(row_kernel(family, z, a)(e), K(e))
        expect_equal(row_kernel(family(), z, a)(e), K(e))
    }
    # Omitted weights and explicit unit weights use the same arithmetic.
    one <- bind(y, rep(1, n))
    bare <- bind(y, NULL)
    expect_identical(bare(off), one(off))
    want <- c("value", "gradient", "hessian")
    expect_identical(design_products(layouts[[1L]], rep(.2, ncol(layouts[[1L]])), bare, outputs = want),
                     design_products(layouts[[1L]], rep(.2, ncol(layouts[[1L]])), one, outputs = want))
    K <- bind(y, w)
    for (D in layouts) {
        P <- design_prepare(D)
        X <- as.matrix(D)
        b <- runif(ncol(X), -.2, .2)
        eta <- as.vector(X %*% b) + off
        state <- K(eta)
        ref <- list(value = state$value,
                    gradient = drop(crossprod(X, state$gradient)),
                    hessian = crossprod(X, X * state$hessian), eta = eta)
        expect_equal(design_products(D, b, K, offset = off, outputs = c("value", "gradient", "hessian", "eta")), ref)
        expect_equal(design_products(P, b, K, outputs = "value", offset = off), ref["value"])
        expect_equal(design_products(P, b, K, outputs = c("value", "gradient"), offset = off), ref[c("value","gradient")])
        expect_equal(design_products(P, b, K, offset = off, outputs = "diag_hessian"),
                     list(diag_hessian = diag(ref$hessian)))
        scores <- rowsum(state$gradient*X, cluster, reorder = FALSE)
        expect_equal(design_products(P, b, K, offset = off,
                                 outputs = c("scores","curvature","eta"), by = cluster),
                     list(scores = scores, curvature = state$hessian, eta = eta))
    }
}
expect_equal(row_kernel(binomial, c(TRUE,FALSE))(c(0,0))$gradient, c(-.5,.5))
expect_error(row_kernel("other", 1))
expect_error(row_kernel(binomial("probit"), 1))
expect_error(row_kernel("huber", 1, delta = 0))
expect_error(row_kernel("poisson", 1, delta = 1))
expect_error(row_kernel("logit", 2))
expect_error(row_kernel("poisson", -1))
expect_error(row_kernel("gaussian", Inf))
expect_error(row_kernel("gaussian", 1, -1))
expect_error(row_kernel("gaussian", 1:2, 1))
expect_error(row_kernel("gaussian", 1)(1:2))
expect_error(row_kernel("gaussian", 1)(NaN))
expect_error(design_products(matrix(1,2), 1, row_kernel("gaussian", 1), outputs = "value"))
expect_true(inherits(tryCatch(design_products(matrix(1), 1000, row_kernel("poisson", 1), outputs = "value"),
                             error = identity), "xtx_invalid_trial"))
expect_equal(design_products(matrix(1), 1000, row_kernel("poisson", 1, 0), outputs = "value")$value, 0)
