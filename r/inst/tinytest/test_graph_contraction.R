if (!at_home()) exit_file("at home only: not run on CRAN")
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
        v <- design_compute(diag(m %*% t(D)))
        list(v, m)
    }), list(diag(A), M))
    expect_equal(design_fuse({
        m <- D %*% V
        list(diag(m %*% t(D)), sum(m))
    }), list(diag(A), sum(M)))
    huge <- V * 1e110
    expect_equal(design_fuse({diag(D %*% huge %*% t(D))}), diag(D %*% huge %*% t(D)))
    bad <- V
    bad[p, p] <- Inf
    expect_error(design_fuse({diag(D %*% bad %*% t(D))}))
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
    expect_equal(design_fuse({
        z <- D %*% V %*% t(D)
        list(diag(t(z), names = FALSE), diag(z))
    }), list(diag(t(A), names = FALSE), diag(A)))
    expect_equal(design_fuse({
        z <- D %*% huge %*% t(D)
        list(diag(z), diag(t(z)))
    }), rep(list(diag(D %*% huge %*% t(D))), 2L))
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
    expect_equal(design_fuse({
        v <- solve(crossprod(D))
        list(v, diag(D %*% v %*% t(D)))
    }), list(solve(crossprod(D)), diag(D %*% solve(crossprod(D)) %*% t(D))))
    expect_error(design_fuse({diag(D %*% colSums(D) %*% t(D))}))
}

## Keep the matrix product's handling of cancellation.
Y <- design_matrix(matrix(1, 1, 3))
Z <- matrix(c(1e16, 1, -1e16), 1)
expect_equal(design_fuse({diag(Z %*% t(Y))}), diag(Z %*% t(Y)))
Vcancel <- diag(as.vector(Z))
expect_equal(design_fuse({diag(Y %*% Vcancel %*% t(Y))}), diag(Y %*% Vcancel %*% t(Y)))
Y <- design_matrix(~ 0 + x + y + z, data.frame(x = rep(1, 3), y = rep(1, 3), z = rep(1, 3)))
expect_equal(design_fuse({diag(Y %*% Vcancel %*% t(Y))}), diag(Y %*% Vcancel %*% t(Y)))

## Check block boundaries without forming a square covariance.
for (D2 in list(design_matrix(~ x * g, data.frame(x = rep(df$x, 700), g = rep(df$g, 700))),
                design_matrix(matrix(rnorm(36001L * 8L), ncol = 8L)))) {
    V2 <- matrix(rnorm(ncol(D2)^2), ncol(D2))
    expect_equal(design_fuse({diag(D2 %*% V2 %*% t(D2))}), unname(rowSums((D2 %*% V2) * as.matrix(D2))))
}

## The native contraction reads factor contrasts in design column order.
n <- 5003L
df <- data.frame(x = rnorm(n), f = factor(seq_len(n) %% 5L), i = seq_len(n) %% 3L,
                 h = factor(seq_len(n) %% 4L), b = seq_len(n) %% 2L == 0L)
contrasts(df$f) <- contr.helmert(nlevels(df$f))
D2 <- design_matrix(~ x * f + i * h + b, df)
V2 <- matrix(rnorm(ncol(D2)^2), ncol(D2))
expect_equal(design_fuse({diag(D2 %*% V2 %*% t(D2))}),
             unname(rowSums((D2 %*% V2) * as.matrix(D2))))

if (at_home()) {
    steps <- function(x) {
        plan <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, x)
        names(plan$steps)
    }
    expect_identical(design_fuse({
        z <- diag(D %*% V %*% t(D))
        steps(z)
    }), c("stream", "collect"))
    expect_identical(design_fuse({
        z <- D %*% V %*% t(D)
        steps(list(diag(z), diag(t(z))))
    }), c("stream", "copy", "collect"))
    expect_true(design_fuse({
        z <- diag(D %*% solve(crossprod(D)) %*% t(D))
        "stream" %in% steps(z)
    }))
    expect_true(design_fuse({
        m <- D %*% V
        z <- diag(m %*% t(D))
        "contraction" %in% steps(list(z, m))
    }))
    expect_true(design_fuse({
        m <- D %*% V
        z <- diag(m %*% t(D))
        "contraction" %in% steps(list(z, sum(m)))
    }))
    expect_true(design_fuse({
        a <- D %*% V %*% t(D)
        z <- diag(a)
        !any(c("stream", "contraction") %in% steps(list(z, a)))
    }))
    expect_identical(design_fuse({
        z <- diag(t(crossprod(D)))
        steps(z)
    }), c("diagonal", "collect"))
}
