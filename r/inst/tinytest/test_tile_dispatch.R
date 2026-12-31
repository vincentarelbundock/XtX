if (!at_home()) exit_file("at home only")
library(XtX)
x <- seq(-4, 4, length.out = 257)
D <- design_matrix(~ x, data.frame(x))
coef <- c(0.1, -0.75)
eta <- D %*% coef
expect_equal(design_fuse({plogis(D %*% coef)}), plogis(eta))
expect_equal(design_fuse({plogis(D %*% coef, 0.5, 2, FALSE, TRUE)}),
             plogis(eta, 0.5, 2, FALSE, TRUE))
expect_equal(design_fuse({plogis(x)}), stats::plogis(x))
expect_equal(design_fuse({expm1(log1p(abs(D %*% coef)))}), abs(eta))
expect_error(local({
    plogis <- function(q) 2 * q
    design_fuse({plogis(D %*% coef)})
}), "Masked function")
expect_equal(local({
    plogis <- function(q) stop("unused")
    design_fuse({sum(D %*% coef)})
}), sum(eta))

## Solves may consume the small outputs without exposing row nodes.
y <- as.double(x > 0)
step <- function(keep) {
    if (keep) return(design_fuse({
        q <- D %*% coef
        p <- plogis(q)
        w <- p * (1 - p)
        a <- crossprod(D, w * D)
        b <- crossprod(D, w * q + (y - p))
        target <- list(a = a, b = b, beta = solve(a, b), mu = p)
        first <- design_explain(target, analyze = TRUE)
        list(first = first, fit = target)
    }))
    design_fuse({
        q <- D %*% coef
        p <- plogis(q)
        w <- p * (1 - p)
        a <- crossprod(D, w * D)
        b <- crossprod(D, w * q + (y - p))
        target <- list(a = a, b = b, beta = solve(a, b))
        preview <- design_explain(target, details = TRUE)
        first <- design_explain(target, analyze = TRUE)
        again <- design_explain(target, analyze = TRUE)
        list(preview = preview, first = first, again = again, fit = target, mu = p)
    })
}
old <- options(xtx.graph_tiles = FALSE)
ref <- step(TRUE)$fit
options(xtx.graph_tiles = TRUE)
fit <- step(FALSE)
expect_equal(fit$fit, ref[1:3])
expect_equal(fit$mu, ref$mu)
expect_true("tiled row expressions" %in% fit$preview$optimizations)
expect_true("tiled row expressions" %in% fit$first$optimizations)
expect_false("tiled row expressions" %in% fit$again$optimizations)
keep <- step(TRUE)
expect_false("tiled row expressions" %in% keep$first$optimizations)
expect_equal(keep$fit, ref)
options(old)

inverse_link <- function(x, inverse) inverse(x)
expect_error(design_fuse({inverse_link(D %*% coef, plogis)}), "outside design_fuse")

## The same step should tile a dense design without expanding w * D.
D <- design_matrix(as.matrix(D))
dense <- step(FALSE)
expect_true("tiled row expressions" %in% dense$first$optimizations)
expect_equal(dense$fit, ref[1:3])
