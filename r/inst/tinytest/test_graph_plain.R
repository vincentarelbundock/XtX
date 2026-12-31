library(XtX)

set.seed(38)
plain_steps <- function(x) {
    plan <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, x)
    names(plan$steps)
}
for (p in c(1L, 5L)) {
    x <- matrix(rnorm(37L * p), 37L, p)
    y <- rnorm(nrow(x))
    v <- matrix(rnorm(p * p), p)
    for (dn in list(NULL, list(rep("a", 37L), NULL),
                    list(rows = as.character(seq_len(37L)), predictors = rep("x", p)))) {
        dimnames(x) <- dn
        expected <- list(norms = diag(crossprod(x)), score = crossprod(x, y),
                         variances = diag(x %*% v %*% t(x)))
        z <- design_fuse({
            g <- crossprod(x)
            r <- list(norms = diag(g), score = crossprod(x, y), variances = diag(x %*% v %*% t(x)))
            list(r, plain_steps(r))
        })
        expect_equal(z[[1L]], expected)
        expect_equal(design_fuse({diag(crossprod(x))}), expected$norms)
        expect_true(all(c("panel", "stream") %in% z[[2L]]))
        expect_identical(design_fuse({dimnames(crossprod(x))}), dimnames(crossprod(x)))
        expect_equal(design_fuse({
            g <- crossprod(x)
            list(g[1L, 1L, drop = FALSE], g[, 1L], diag(g, names = FALSE))
        }), list(crossprod(x)[1L, 1L, drop = FALSE], crossprod(x)[, 1L], diag(crossprod(x), names = FALSE)))
        expect_equal(design_fuse({
            m <- x %*% v
            list(m, diag(m %*% base::t(x)), diag(m %*% t(x), names = FALSE))
        }), list(x %*% v, expected$variances, unname(expected$variances)))
        expect_identical(design_fuse({
            g <- base::crossprod(x)
            a <- x %*% v %*% t(x)
            list(g, diag(g), a, diag(a))
        }), list(crossprod(x), expected$norms, x %*% v %*% t(x), expected$variances))
        Y <- matrix(y, dimnames = list(NULL, outcome = "one"))
        expect_equal(design_fuse({list(diag(crossprod(x)), crossprod(x, Y))}),
                     list(expected$norms, crossprod(x, Y)))
    }
}

## Keep a separate operand role and value for each use.
a <- unname(x)
b <- a
b[1L, 1L] <- 10
expect_equal(design_fuse({
    x <- a
    old <- crossprod(x)
    x[1L, 1L] <- 10
    list(diag(old), diag(crossprod(x)), crossprod(x, a), diag(x %*% v %*% t(a)))
}), list(diag(crossprod(a)), diag(crossprod(b)), crossprod(b, a), diag(b %*% v %*% t(a))))
expect_equal(design_fuse({
    v <- crossprod(a)
    list(diag(v), v %*% v)
}), list(diag(crossprod(a)), crossprod(a) %*% crossprod(a)))
expect_identical(design_fuse({crossprod(a, cbind(y, -y))}), crossprod(a, cbind(y, -y)))
for (entry in c(NA_real_, NaN, Inf, 1e200)) {
    b <- a
    b[1L, 1L] <- entry
    expect_equal(design_fuse({diag(crossprod(b))}), diag(crossprod(b)))
    expect_equal(design_fuse({list(diag(crossprod(b)), crossprod(b, y), diag(b %*% v %*% t(b)))}),
                 list(diag(crossprod(b)), crossprod(b, y), diag(b %*% v %*% t(b))))
}
for (b in list(matrix(1:6, 2L), matrix(1i, 2L, 3L), matrix(numeric(), 0L, 2L), matrix(numeric(), 3L, 0L))) {
    expect_identical(design_fuse({crossprod(b)}), crossprod(b))
}
local({
    old <- options(matprod = "internal")
    on.exit(options(old))
    expect_identical(design_fuse({diag(crossprod(a))}), diag(crossprod(a)))
})
local({
    t <- function(x) base::t(x) * 2
    crossprod <- function(x, y) base::crossprod(x) * 2
    expect_equal(design_fuse({diag(a %*% v %*% t(a))}), diag(a %*% v %*% t(a)))
    expect_identical(design_fuse({crossprod(a, stop("unused"))}), crossprod(a))
})
expect_error(design_fuse({crossprod(a, y[-1L])}), "non-conformable")
expect_error(design_fuse({a %*% v[-1L, ]}), "non-conformable")
