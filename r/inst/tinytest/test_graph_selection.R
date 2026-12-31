if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
for (D in list(design_matrix(~ wt * factor(cyl), mtcars),
               design_matrix(cbind(x = mtcars$wt, y = mtcars$mpg)))) {
    G <- crossprod(D)
    j <- c(2L, 1L, 2L)
    expect_equal(design_fuse({
        a <- crossprod(D)
        list(a[, 2], a[1, 2], a[2, ], a[j, 2, drop = FALSE], diag(a))
    }), list(G[, 2], G[1, 2], G[2, ], G[j, 2, drop = FALSE], diag(G)))
    expect_equal(design_fuse({crossprod(D)[j, j]}), G[j, j])
    expect_equal(design_fuse({
        a <- crossprod(D)
        list(a, a[, 1], a[-1, 2])
    }), list(G, G[, 1], G[-1, 2]))
    w <- mtcars$hp
    expect_equal(design_fuse({crossprod(D, weights = w)[, 1]}), crossprod(D, weights = w)[, 1])
    expect_error(design_fuse({crossprod(D)[1, 999]}))
}
D <- design_matrix(cbind(x = mtcars$wt))
expect_equal(design_fuse({crossprod(D)[, 1]}), crossprod(D)[, 1])
D <- design_matrix(~ wt * factor(cyl), mtcars)
G <- crossprod(D)
expect_equal(design_fuse({
    g <- crossprod(D)
    h <- t(D) %*% D
    list(t(g)[, 2], h[2, 1], g[1, 2], h[2, , drop = FALSE], sum(diag(t(g))))
}), list(G[, 2], G[2, 1], G[1, 2], G[2, , drop = FALSE], sum(diag(G))))
b <- seq_len(ncol(D))
expect_equal(design_fuse({
    g <- crossprod(D)
    list(g %*% b, g[2, 1], sum(g))
}), list(G %*% b, G[2, 1], sum(G)))
expect_equal(design_fuse({
    list(crossprod(D), crossprod(D)[, 2], crossprod(D)[2, 3, drop = FALSE])
}), list(G, G[, 2], G[2, 3, drop = FALSE]))

# A large rectangle or axis request defers to the ordinary symmetric Gram.
local({
    D <- design_matrix(matrix(seq_len(137 * 20), 137))
    k <- 20:2
    h <- 1:10
    step <- function(i, j) {
        node <- list(op = "[", args = list(NULL, i, j))
        XtX:::xtx_step_selection(c(-1L, 0L), function(id) D, list(node))
    }
    expect_null(step(k, k))
    expect_null(step(quote(expr = ), h))
    expect_equal(design_fuse({crossprod(D)[k, k]}), crossprod(D)[k, k])
    expect_equal(design_fuse({crossprod(D)[, h]}), crossprod(D)[, h])
})

local({
    D <- design_matrix(~ wt * factor(cyl), mtcars)
    i <- rep(c(2, 1, 2), 20)
    j <- rep(c(3, 4), 25)
    node <- list(op = "[", args = list(NULL, i, j))
    answer <- XtX:::xtx_step_selection(c(-1L, 0L), function(id) D, list(node))
    expect_equal(answer[[2L]][[1L]], crossprod(D)[i, j])
})
