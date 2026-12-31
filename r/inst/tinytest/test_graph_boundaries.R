if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## Compare values and inspect the plan before forcing any of the outputs.
boundary_steps <- function(x) {
    plan <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, x)
    names(plan$steps)
}

X <- cbind(a = 1:12 / 7, b = sin(1:12), c = cos(1:12))
Y <- X + 1
y <- seq_len(nrow(X)) / 3
A <- crossprod(X)
B <- crossprod(Y)
out <- design_fuse({
    g <- crossprod(X)
    alias <- g
    before <- diag(g)
    g <- crossprod(Y)
    after <- diag(g)
    g <- g + alias
    list(alias, before, after, g)
})
expect_equal(out, list(A, diag(A), diag(B), B + A))

## Only live pure operations run. An ordinary warning or error still
## occurs at its statement, even when its value will be overwritten.
unused <- design_fuse({
    g <- crossprod(X)
    bad <- sqrt(-abs(g))
    g <- solve(g - g)
    g <- crossprod(Y)
    plan <- design_explain(g)
    list(plan, g)
})
expect_identical(unused[[1L]]$stage < 0, !unused[[1L]]$output)
expect_equal(unused[[2L]], B)
expect_warning(design_fuse({z <- warning("recorded effect"); z <- 1}), "recorded effect")
expect_error(design_fuse({z <- stop("early error"); z <- 1}), "early error")
expect_error(design_fuse({g <- crossprod(X); design_compute(solve(g - g)); 1}), "singular")

## A branch or an opaque call may force an operand, while independent
## work on either side remains eligible for a shared traversal.
events <- new.env(parent = emptyenv())
events$log <- character()
mark <- function(value, tag) {
    events$log <- c(events$log, tag)
    value
}
opaque <- function(value) {
    substitute(value)
    stopifnot(is.double(value), is.matrix(value))
    events$log <- c(events$log, "opaque")
    sum(value)
}
out <- design_fuse({
    d <- diag(crossprod(X))
    g <- crossprod(Y)
    if (sum(g) > 0 || stop("short circuit")) mark(1, "yes") else stop("wrong branch")
    total <- opaque(g)
    i <- 0L
    while (i < 2L) i <- mark(i + 1L, "while")
    for (j in 1:2) total <- mark(total + j, "for")
    pair <- list(d, crossprod(X, y))
    list(total, pair, boundary_steps(pair))
})
expect_identical(events$log, c("yes", "opaque", "while", "while", "for", "for"))
expect_equal(out[[1L]], sum(B) + 3)
expect_equal(out[[2L]], list(diag(A), crossprod(X, y)))
expect_true("panel" %in% out[[3L]])

## An out-of-bounds linear selection is proposed, then declined. R returns
## NA. Neither replanning nor a second explicit read reruns the selector.
events$log <- character()
out <- design_fuse({
    g <- crossprod(X)
    value <- g[mark(999L, "index")]
    g <- crossprod(Y)
    pair <- list(value, diag(g))
    plan <- boundary_steps(pair)
    first <- design_compute(pair)
    list(plan, first, pair)
})
expect_identical(events$log, "index")
expect_true("selection" %in% out[[1L]])
expect_equal(out[[2L]], list(A[999L], diag(B)))
expect_identical(out[[3L]], out[[2L]])
events$log <- character()
expect_error(design_fuse({
    g <- crossprod(X)
    bad <- g[mark(999L, "index"), 1L]
    design_compute(bad)
    mark(0, "unreachable")
}), "subscript out of bounds")
expect_identical(events$log, "index")

## A warned computation is evaluated just once across cached reads.
events$log <- character()
out <- withCallingHandlers(design_fuse({
    z <- sqrt(-abs(crossprod(X)))
    a <- design_compute(z)
    list(a, design_compute(z), z)
}), warning = function(w) {
    events$log <- c(events$log, conditionMessage(w))
    invokeRestart("muffleWarning")
})
expect_identical(length(events$log), 1L)
expect_true(all(is.nan(out[[1L]])))
expect_identical(out[[1L]], out[[2L]])
expect_identical(out[[1L]], out[[3L]])

## Replacing an element modifies the binding being assigned to. Its old
## aliases, cached result, selector and design arguments retain their values.
for (source in list(X, design_matrix(X))) {
    out <- design_fuse({
        g <- crossprod(source)
        alias <- g
        j <- c(1L, 2L)
        old <- g[, j]
        j[2L] <- 3L
        current <- g[, j]
        cache <- design_compute(g)
        cache[1L, 1L] <- 7
        g[2L, 2L] <- 8
        list(old, current, alias, cache, g)
    })
    first <- second <- A
    first[1L, 1L] <- 7
    second[2L, 2L] <- 8
    expect_equal(out, list(A[, 1:2], A[, c(1L, 3L)], A, first, second))
}
D <- design_matrix(~ wt * factor(cyl), mtcars)
w <- mtcars$mpg
w2 <- w
w2[1L] <- 0
out <- design_fuse({
    weights <- w
    old <- crossprod(D, weights = weights)
    weights[1L] <- 0
    new <- crossprod(D, weights = weights)
    list(old, new)
})
expect_equal(out, list(crossprod(D, weights = w), crossprod(D, weights = w2)))

## Moving a call head into a wrapper must retain function-mode lookup,
## even when a non-function binding of the same name occurs first.
local({
    t <- crossprod <- `%*%` <- diag <- get <- 4L
    V <- base::diag(ncol(X))
    expect_identical(design_fuse({crossprod(X)}), A)
    expect_equal(design_fuse({diag(X %*% V %*% t(X))}), diag(X %*% V %*% t(X)))
    expect_equal(design_fuse({diag(crossprod(X))}), diag(A))
    expect_equal(design_fuse({base::diag(base::crossprod(X))}), diag(A))
    expect_equal(design_fuse({list(t, crossprod, diag, get, `%*%`)}), rep(list(4L), 5L))
})
