if (!at_home()) exit_file("at home only")
library(XtX)
previous_threads <- options(xtx.threads = 1L)

source("inspect_graph.R")

## Check plan selection as well as numerical agreement. Ineligible cases
## must keep the original operations and all requested intermediates.
tile_plans <- function(x) {
    force(x)  # Finish recording inline expressions before the planner reads node state.
    steps <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, x)$steps
    lapply(unname(steps[names(steps) == "rows"]), function(s) {
        results <- XtX:::xtx_row_code(s)$results
        ifelse(results[2L, ] < 0L, "value", ifelse(results[3L, ] < 0L, "rhs", "gram"))
    })
}
## The planned pass runs, and gives the results.
ran <- function(x) {
    plan <- design_explain(x, analyze = TRUE)
    "tiled row expressions" %in% plan$optimizations
}
X <- design_matrix(~ wt + hp, mtcars)
b <- c(-1, 0.2, 0.005)
y <- mtcars$am
off <- seq(-0.1, 0.1, length.out = nrow(X))
eta <- X %*% b + off
m <- plogis(eta)
w <- m * (1 - m)
z <- eta + (y - m) / w
expected <- list(G = crossprod(X, weights = w), B = crossprod(X, w * z),
                 loss = sum(log1p(exp(eta)) - eta * y))
for (style in 1:3) {
    got <- inspect_graph({
        eta <- X %*% b + off
        m <- plogis(eta)
        w <- m * (1 - m)
        z <- eta + (y - m) / w
        G <- switch(style, crossprod(X, weights = w), crossprod(X, w * X), crossprod(X, X * w))
        ans <- list(G = G, B = crossprod(X, w * z), loss = sum(log1p(exp(eta)) - eta * y))
        plans <- tile_plans(ans)
        run <- ran(ans)
        stopifnot(length(plans) == 1L, identical(plans[[1L]], c("gram", "rhs", "value")), run)
        ans
    })
    expect_equal(got, expected)
}
## Direct vector inputs require no predictor. Preserve the response name.
Y <- matrix(y, ncol = 1L, dimnames = list(NULL, "response"))
weights <- as.vector(w)
plain <- inspect_graph({
    ans <- list(G = crossprod(X, X, weights = weights), B = crossprod(X, weights * Y))
    plans <- tile_plans(ans)
    run <- ran(ans)
    stopifnot(length(plans) == 1L, identical(plans[[1L]], c("gram", "rhs")), run)
    ans
})
expect_equal(plain, list(G = expected$G, B = crossprod(X, weights * Y)))

## Returning a row intermediate or using it in a second reduction keeps
## the shared operation live. Reject other prediction shapes as well.
eligible <- inspect_graph({
    eta <- X %*% b
    w <- exp(eta)
    ans <- list(crossprod(X, weights = w), crossprod(X, w * y))
    c(length(tile_plans(ans)), length(tile_plans(c(ans, list(w)))),
      length(tile_plans(c(ans, list(mean(eta))))))
})
expect_identical(eligible, c(1L, 0L, 0L))
expect_equal(inspect_graph({
    eta <- X %*% cbind(b, b)
    length(tile_plans(list(crossprod(X, weights = eta), crossprod(X, eta * y))))
}), 0L)
expect_equal(inspect_graph({
    eta <- X %*% b
    length(tile_plans(list(crossprod(X, weights = cos(eta)), crossprod(X, eta * y))))
}), 0L)
## Rejected arithmetic must still report the ordinary R error.
wrong_shape <- matrix(1, 2L, 2L)
expect_error(design_fuse({
    eta <- X %*% b
    list(crossprod(X, weights = eta), crossprod(X, eta * wrong_shape))
}), "non-conformable")

## Integer and logical responses stay in their original representation.
for (response in list(as.integer(y), y != 0)) {
    result <- inspect_graph({
        eta <- X %*% b
        m <- exp(eta)
        ans <- list(crossprod(X, weights = m), crossprod(X, m * eta + (response - m)))
        plans <- tile_plans(ans)
        run <- ran(ans)
        stopifnot(length(plans) == 1L, run)
        ans
    })
    q <- X %*% b
    mu <- exp(q)
    expect_equal(result, list(crossprod(X, weights = mu), crossprod(X, mu * q + (response - mu))))
}

## Only scalar row scaling can broadcast an explicit scalar.
expect_error(design_fuse({ list(crossprod(X, weights = 1), crossprod(X, y)) }), "one value per row")

## Absolute and quantile losses share predictions with their gradients,
## without requesting or allocating a p by p matrix.
D <- design_matrix(~ wt + factor(cyl), mtcars)
beta <- numeric(ncol(D))
target <- mtcars$wt - mtcars$wt[1L]  # include a zero residual
tau <- 0.35
for (quantile in c(FALSE, TRUE)) {
    ans <- inspect_graph({
        e <- D %*% beta - target
        if (quantile) {
            g <- tau - (e < 0)
            value <- sum(e * g)
        } else {
            g <- sign(e)
            value <- sum(abs(e))
        }
        result <- list(gradient = crossprod(D, g), value = value)
        plans <- tile_plans(result)
        run <- ran(result)
        stopifnot(length(plans) == 1L, identical(plans[[1L]], c("value", "rhs")), run)
        result
    })
    residual <- D %*% beta - target
    slope <- if (quantile) tau - (residual < 0) else sign(residual)
    expect_equal(ans, list(gradient = crossprod(D, slope), value = sum(residual * slope)))
}
counts <- design_fuse({
    e <- D %*% beta - target
    gradient <- crossprod(D, sign(e))
    list(gradient = gradient, n = sum(e < 0))
})
expect_identical(counts$n, sum(residual < 0))
## A gradient and a sum on different designs each get their own pass.
## A prediction that the caller gets is computed once, apart.
expect_identical(inspect_graph({
    e <- D %*% beta - target
    gradient <- crossprod(D, sign(e))
    other <- sum(abs(X %*% b))
    c(length(tile_plans(gradient)), length(tile_plans(list(gradient, other))),
      length(tile_plans(list(gradient, e, sum(abs(e))))))
}), c(1L, 2L, 0L))
expect_equal(design_fuse({crossprod(D, sign(D %*% beta - target))}), crossprod(D, sign(residual)))

## The column name of the coefficients is that of the products made in one pass.
beta <- matrix(seq_len(ncol(D)) / 10, dimnames = list(NULL, "k"))
V <- diag(ncol(D))
expect_equal(design_fuse({
    list(D %*% beta, quadratic_diagonal(D, V), crossprod(D, exp(D %*% beta)), crossprod(D, D %*% beta - cbind(q = target)))
}), list(D %*% beta, quadratic_diagonal(D, V), crossprod(D, exp(D %*% beta)), crossprod(D, D %*% beta - cbind(q = target))))

options(previous_threads)
