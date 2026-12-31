library(XtX)
set.seed(854)
n <- 53L
df <- data.frame(x = rnorm(n), g = factor(seq_len(n) %% 4L))
for (D in list(design_matrix(~ x * g, df), design_matrix(cbind(a = 1, b = df$x)))) {
    p <- ncol(D)
    V <- matrix(rnorm(p * p), p)
    M <- D %*% V
    A <- M %*% t(D)
    expect_equal(design_fuse({diag(D %*% V %*% t(D))}), diag(A))
    expect_equal(design_fuse({
        m <- D %*% V
        list(m, diag(m %*% t(D), names = FALSE))
    }), list(M, diag(A)))
    expect_equal(design_fuse({
        a <- D %*% V %*% t(D)
        list(a, diag(a))
    }), list(A, diag(A)))
    expect_equal(design_fuse({
        a <- D %*% V %*% t(D)
        s <- design_compute(diag(a))
        list(s, a)
    }), list(diag(A), A))
    expect_equal(design_fuse({diag(t(crossprod(D)))}), diag(crossprod(D)))
    expect_equal(design_fuse({diag(t(D %*% V %*% t(D)))}), diag(t(A)))
    W <- M[1:9, , drop = FALSE]
    expect_equal(design_fuse({diag(W %*% t(D))}), diag(W %*% t(D)))
    Z <- M
    Z[1, 1] <- 1e130
    expect_equal(design_fuse({diag(Z %*% t(D))}), diag(Z %*% t(D)))
    Z[1, 1] <- Inf
    expect_error(design_fuse({diag(Z %*% t(D))}))
    expect_error(design_fuse({diag(D %*% V[, -1, drop = FALSE] %*% t(D))}))
    expect_equal(design_fuse({diag(D %*% solve(crossprod(D)) %*% t(D))}),
                 diag(D %*% solve(crossprod(D)) %*% t(D)))
}

## Keep the matrix product's handling of cancellation.
Y <- design_matrix(matrix(1, 1, 3))
Z <- matrix(c(1e16, 1, -1e16), 1)
expect_equal(design_fuse({diag(Z %*% t(Y))}), diag(Z %*% t(Y)))

if (at_home()) {
    steps <- function(x) {
        plan <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, x)
        names(plan$steps)
    }
    expect_true(design_fuse({
        z <- diag(D %*% V %*% t(D))
        "contraction" %in% steps(z)
    }))
    expect_true(design_fuse({
        a <- D %*% V %*% t(D)
        z <- diag(a)
        !"contraction" %in% steps(list(z, a))
    }))
    expect_identical(design_fuse({
        z <- diag(t(crossprod(D)))
        steps(z)
    }), c("diagonal", "collect"))
}
