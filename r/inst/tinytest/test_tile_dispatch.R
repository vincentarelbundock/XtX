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
expect_equal(local({
    plogis <- function(q) 2 * q
    design_fuse({plogis(D %*% coef)})
}), 2 * eta)
expect_equal(local({
    plogis <- function(q) stop("unused")
    design_fuse({sum(D %*% coef)})
}), sum(eta))

## Solves may consume the small outputs without exposing row nodes.
y <- as.double(x > 0)
step <- function(reuse, keep) design_fuse({
    q <- D %*% coef
    p <- plogis(q)
    w <- p * (1 - p)
    a <- crossprod(D, w * D)
    b <- crossprod(D, w * q + (y - p))
    target <- list(a = a, b = b, beta = solve(a, b))
    if (keep) target$mu <- p
    if (reuse) {
        preview <- design_explain(target, details = TRUE)
        first <- design_explain(target, analyze = TRUE)
        again <- design_explain(target, analyze = TRUE)
        list(preview = preview, first = first, again = again, fit = target, mu = p)
    } else target
})
old <- options(xtx.graph_tiles = FALSE)
ref <- step(FALSE, TRUE)
options(xtx.graph_tiles = TRUE)
fit <- step(TRUE, FALSE)
expect_equal(fit$fit, ref[1:3])
expect_equal(fit$mu, ref$mu)
expect_true("tiled row expressions" %in% fit$preview$optimizations)
expect_true("tiled row expressions" %in% fit$first$optimizations)
expect_false("tiled row expressions" %in% fit$again$optimizations)
keep <- step(TRUE, TRUE)
expect_true("tiled row expressions" %in% keep$first$optimizations)
expect_equal(keep$fit, ref)
options(old)

inverse_link <- function(x, inverse) inverse(x)
expect_equal(design_fuse({inverse_link(D %*% coef, plogis)}), stats::plogis(eta))

## The same step should tile a dense design without expanding w * D.
D <- design_matrix(as.matrix(D))
dense <- step(TRUE, FALSE)
expect_true("tiled row expressions" %in% dense$first$optimizations)
expect_equal(dense$fit, ref[1:3])

## Save several registers, preserving the column name and discarding
## all worker results when the final response is missing.
n <- 70007L
x <- seq(-1, 1, length.out = n)
D <- design_matrix(~ x, data.frame(x))
b <- matrix(c(.5, -.25), dimnames = list(NULL, "fit"))
returned <- function() design_fuse({
    eta <- D %*% b
    mu <- plogis(eta)
    w <- mu * (1 - mu)
    z <- list(eta, mu, w, crossprod(D, weights = w), crossprod(D, y - mu), sum(eta * y))
    info <- design_explain(z, analyze = TRUE)
    list(z, info$optimizations)
})
old <- options(xtx.graph_tiles = TRUE)
for (threads in c(1L, 4L)) for (bad in c(FALSE, TRUE)) {
    y <- cos(x)
    if (bad) y[n] <- NA_real_
    o <- options(xtx.threads = threads, xtx.graph_tiles = FALSE)
    ref <- returned()[[1L]]
    options(xtx.graph_tiles = TRUE)
    got <- returned()
    expect_equal(got[[1L]], ref)
    expect_identical("tiled row expressions" %in% got[[2L]], !bad)
    options(o)
}
options(old)
