if (!at_home()) exit_file("Planner internals")
library(XtX)
set.seed(18)
data <- data.frame(x = rnorm(120), g = factor(rep(letters[1:3], 40)))
D <- design_matrix(~ x * g, data)
D1 <- design_matrix(~ x * g, data[120:1, ])
steps <- function(x) {
    g <- XtX:::xtx_graph_context$current
    names(XtX:::xtx_plan_request(g, g$nodes[x])$steps)
}
for (X in list(D, D1 - D, rnorm(120) * D, D[, c(1L, 3L)], D[, c(3L, 2L, 3L)])) {
    p <- ncol(X)
    V <- matrix(rnorm(p*p), p)
    V <- V + t(V)
    b <- matrix(rnorm(p), p, dimnames = list(NULL, "fit"))
    expect_true(design_fuse({
        q <- diag(X %*% V %*% t(X))
        "stream" %in% steps(3L)
    }))
    expect_true(design_fuse({
        fit <- X %*% b
        q <- diag(X %*% V %*% t(X))
        "predict" %in% steps(c(1L, 4L))
    }))
    expect_equal(design_fuse({
        list(X %*% b, diag(X %*% V %*% t(X)))
    }), list(X %*% b, diag(X %*% V %*% t(X))))
}

## Symmetry alone does not justify combining V[i,j] and V[j,i].
Y <- design_matrix(~ x * g, data.frame(x = rep(1, 60), g = factor(rep(letters[1:20], 3))))
V <- matrix(0, ncol(Y), ncol(Y))
b <- rep(1, ncol(Y))
for (a in list(c(1, -1e16, -1e16, 2e16), c(1, -1e16, 1e16, 0))) {
    V[1:2, 1:2] <- a
    expected <- diag(Y %*% V %*% t(Y))
    expect_equal(expected, rep(0, nrow(Y)))
    expect_equal(design_fuse({diag(Y %*% V %*% t(Y))}), expected)
    expect_equal(design_fuse({list(diag(Y %*% V %*% t(Y)), Y %*% b)}), list(expected, Y %*% b))
}

## Fail if a retry ever executes the square covariance, even on small inputs.
covariance_ran <- function() {
    g <- XtX:::xtx_graph_context$current
    any(vapply(g$nodes, function(node) node$op == "%*%" && node$done &&
        identical(dim(node$value), rep(nrow(D), 2L)), NA))
}
V <- diag(ncol(D))
s <- runif(nrow(D))
delta <- as.matrix(D1) - as.matrix(D)
expect_equal(design_fuse({
    E <- D1 - D
    Z <- E %*% V %*% t(E)
    q <- design_compute(diag(Z))
    list(q, covariance_ran())
}), list(unname(rowSums(delta^2)), FALSE))
expect_equal(design_fuse({
    Z <- (D1 - D) %*% V %*% t(D1 - D)
    q <- design_compute(diag(Z))
    list(q, covariance_ran())
}), list(unname(rowSums(delta^2)), FALSE))
expect_equal(design_fuse({
    E <- s * D
    Z <- E %*% V %*% t(E)
    q <- design_compute(diag(Z))
    list(q, covariance_ran())
}), list(unname(rowSums((s * as.matrix(D))^2)), FALSE))
