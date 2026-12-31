library(XtX)
set.seed(351)
dat <- data.frame(x = rnorm(117), g = factor(seq_len(117) %% 5L))
for (D in list(design_matrix(~x * g, dat), design_matrix(matrix(1:120, 20)),
               design_matrix(cbind(a = 1, b = dat$x, c = 3, d = 4)))) {
    G <- crossprod(D)
    p <- ncol(D)
    ij <- cbind(c(u = 1, v = 2, w = 1, t = p), c(2, 1, 2, p))
    ji <- ij[, 2:1]
    linear <- c(1L, 2L, p + 1L, p * p)
    a <- c(1, p, 1)
    b <- c(1, 2, 3)
    expect_equal(design_fuse({crossprod(D)[ij]}), G[ij])
    expect_equal(design_fuse({crossprod(D)[ij, drop = FALSE]}), G[ij, drop = FALSE])
    expect_equal(design_fuse({crossprod(D)[linear]}), G[linear])
    expect_equal(design_fuse({
        g <- crossprod(D)
        list(g[ij], t(g)[ji], g[a, b], g[b, a], g[2, 1, drop = FALSE],
             g[, 1], g[b, 1, drop = FALSE], g[a, 3], g[linear], diag(g))
    }), list(G[ij], G[ji], G[a, b], G[b, a], G[2, 1, drop = FALSE],
             G[, 1], G[b, 1, drop = FALSE], G[a, 3], G[linear], diag(G)))
    expect_equal(design_fuse({list(crossprod(D), crossprod(D)[ij])}), list(G, G[ij]))
    expect_equal(design_fuse({
        g <- crossprod(D)
        z <- design_compute(g[ij])
        list(z, g)
    }), list(G[ij], G))
    if (!is.null(colnames(D))) {
        nm <- colnames(D)
        chars <- cbind(nm[a], nm[b])
        expect_equal(design_fuse({list(crossprod(D)[chars], crossprod(D)[nm[b], nm[a]])}),
                     list(G[chars], G[nm[b], nm[a]]))
        expect_error(design_fuse({crossprod(D)["not_here", 1]}))
    }
    invalid <- cbind(1L, p + 1L)
    expect_error(design_fuse({crossprod(D)[invalid]}))
    unusual <- cbind(c(NA_integer_, 0L, 3L), c(3L, 1L, 2L))
    expect_equal(design_fuse({crossprod(D)[unusual]}), G[unusual])
    expect_equal(design_fuse({crossprod(D)[p * p + 1L]}), G[p * p + 1L])
}
if (at_home()) {
    steps <- function(z) {
        plan <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, z)
        names(plan$steps)
    }
    expect_identical(design_fuse({
        z <- list(crossprod(D)[ij], crossprod(D)[a, b], t(crossprod(D))[ji])
        steps(z)
    }), c("selection", "collect"))
}

## Sharing factors between terms must preserve contrast coding. Compare
## the projected moments and the fallback row traversal with dense values.
dat$h <- factor(seq_len(nrow(dat)) %% 3L)
dat$i <- seq_len(nrow(dat)) %% 6L
old <- options("xtx.structured")
for (D in list(design_matrix(~ x * i, dat),
               design_matrix(~ x * g * h + i * h, dat),
               design_matrix(~ x * g + i * h, dat, contrasts.arg = list(g = "contr.sum", h = "contr.helmert")))) {
    p <- ncol(D)
    ij <- cbind(sample.int(p, 93L, TRUE), sample.int(p, 93L, TRUE))
    ref <- crossprod(as.matrix(D))[ij]
    for (enabled in c(TRUE, FALSE)) {
        options(xtx.structured = enabled)
        expect_equal(design_fuse({crossprod(D)[ij]}), ref)
    }
}
options(old)
