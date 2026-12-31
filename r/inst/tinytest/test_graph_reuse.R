if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
D <- design_matrix(~wt * factor(cyl), mtcars)
y <- mtcars$mpg
w <- mtcars$hp
G <- crossprod(D)
expect_equal(design_fuse({
    list(gram_diagonal(D), crossprod(D), crossprod(D), crossprod(D))
}), list(diag(G), G, G, G))
for (X in list(D, design_matrix(as.matrix(D)), D[, c(3, 1, 2)], D[, 1, drop = FALSE])) {
    b <- seq_len(ncol(X))
    V <- diag(ncol(X))
    results <- function() {
        list(gram_diagonal(X, w), crossprod(X, w * X), crossprod(w * X, y),
             X %*% b, quadratic_diagonal(X, V), crossprod(X), gram_diagonal(X))
    }
    expect_equal(eval(call("design_fuse", body(results))), results())
    expect_equal(design_fuse({
        a <- crossprod(X)
        beta <- solve(a, crossprod(X, y))
        list(X %*% beta, quadratic_diagonal(X, solve(a)))
    }), list(X %*% solve(crossprod(X), crossprod(X, y)), quadratic_diagonal(X, solve(crossprod(X)))))
}

## Operations that differ in one argument, or in a value that `==` takes for
## equal, are not one operation.
D <- design_matrix(~ wt + factor(cyl), mtcars)
b <- seq_len(ncol(D)) / 10
e <- D %*% b
got <- design_fuse({
    e <- D %*% b
    s <- sum(e) * 0
    list(design_sweep(e, 1), design_sweep(e, 2), design_sweep(e, 2, "*"), 1 / (s * 0), 1 / (s * -0),
         crossprod(y = e, x = D), crossprod(e, D))
})
expect_equal(got, list(design_sweep(e, 1), design_sweep(e, 2), design_sweep(e, 2, "*"), Inf, -Inf,
                       crossprod(D, e), crossprod(e, D)))

## A copy of a design with other data is another design.
D2 <- D
D2$vars$wt <- mtcars$wt * 10
ref <- lapply(list(D, D2), function(x) crossprod(as.matrix(x)))
expect_equal(design_fuse({list(crossprod(D), crossprod(D2))}), ref)
expect_equal(design_fuse({list(gram_diagonal(D2), crossprod(D))}), list(diag(ref[[2L]]), ref[[1L]]))
expect_equal(crossprod(D, D2), crossprod(as.matrix(D), as.matrix(D2)))

## A number scales a design, but it is not a vector of weights.
expect_error(design_fuse({list(crossprod(D, D * 2), crossprod(D, weights = 2))}), "one value per row")
expect_error(design_fuse({list(crossprod(D, weights = 2), crossprod(D, D * 2))}), "one value per row")
expect_error(design_fuse({list(crossprod(D, D * 2), gram_diagonal(D, weights = 2))}), "length")
w <- mtcars$qsec
expect_equal(design_fuse({list(crossprod(D, w * D), crossprod(D, weights = w), gram_diagonal(D, weights = w))}),
             list(crossprod(D, w * D), crossprod(D, weights = w), gram_diagonal(D, weights = w)))

## The product of two integers can overflow, and a sum of doubles does not.
big <- rep(2L, nrow(D))
twice <- function() design_fuse({
    k <- (D %*% b > -Inf) * 2000000000L
    list(crossprod(D, weights = k), crossprod(D, k * big))
})
expect_warning(got <- twice(), "integer overflow")
expect_true(all(is.na(got[[2L]])))
expect_false(anyNA(got[[1L]]))

## An integer product is not split, and planning its factors again ends (it
## went on forever: each plan dropped what the next one needed).
k <- rep(2L, nrow(D))
results <- function() {
    v <- k + (D %*% b > 0)
    list(gram_diagonal(D, weights = 1L + (D %*% b > 0)), crossprod(D), crossprod(D, v * k), crossprod(D, v),
         crossprod(D, weights = k))
}
expect_equal(eval(call("design_fuse", body(results))), results())

## `D %*% b` is a matrix of one column: it scales the rows, in a block and outside, whatever is computed beside it. A
## matrix of another shape does not.
y <- mtcars$mpg
beside <- list(
    function(w) list(crossprod(D, D * w), crossprod(D, weights = w)),
    function(w) list(crossprod(D, weights = w), crossprod(D, D * w)),
    function(w) list(crossprod(D, weights = w), crossprod(D * w, y)),
    function(w) list(crossprod(D, w * D), crossprod(D, y)),
    function(w) list(crossprod(D / w), gram_diagonal(D, weights = w))
)
b <- rep(0.01, ncol(D))
X <- as.matrix(D)
expect_equal(crossprod(D, exp(D %*% b) * D), crossprod(X, exp(drop(X %*% b)) * X))
for (f in beside) {
    truth <- f(exp(drop(D %*% b)))
    expect_equal(f(exp(D %*% b)), truth)
    block <- substitute({ w <- exp(D %*% b); value }, list(value = body(f)))
    expect_equal(eval(call("design_fuse", block)), truth)
}
for (w in list(matrix(2), matrix(1, nrow(D), 2), matrix(1, 1, nrow(D)))) {
    expect_error(D * w, "can only be scaled by")
    expect_error(design_fuse({ crossprod(D, D * w) }), "can only be scaled by")
}
