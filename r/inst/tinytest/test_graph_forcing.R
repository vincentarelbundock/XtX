if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(124)
X <- matrix(rnorm(80), 20)
b <- rnorm(4)
y <- rnorm(20)
V <- diag(4)

## A condition or an implicit shape query can request a value during
## capture. Its already-computed dependencies must not signal twice.
warning_count <- function(expr) {
    n <- 0L
    withCallingHandlers(force(expr), warning = function(w) {
        n <<- n + 1L
        invokeRestart("muffleWarning")
    })
    n
}
expect_identical(warning_count(design_fuse({
    v <- log(drop(X %*% b))
    G <- crossprod(v * X)
    if (is.na(G[1L])) list(v, G)
})), 1L)
expect_identical(warning_count(design_fuse({
    v <- log(drop(X %*% b))
    list(diag(crossprod(v * X)), v)
})), 1L)

## Iterations use ordinary matrices independently, including products
## inside a helper. Neither a request nor a saved output pins every input.
product <- function(x) crossprod(x)
loop <- function(k) design_fuse({
    result <- list()
    b <- numeric(ncol(X))
    for (i in seq_len(k)) {
        r <- y - X %*% b
        gradient <- crossprod(X, r)
        if (sum(r^2) < 1e-9) break
        b <- b + .001 * drop(gradient)
        result[[i]] <- product(X * i)
    }
    list(b, result, length(XtX:::xtx_graph_context$current$outside))
})
eager <- function(k) {
    b <- numeric(ncol(X))
    for (i in seq_len(k)) {
        r <- y - X %*% b
        if (sum(r^2) < 1e-9) break
        b <- b + .001 * drop(crossprod(X, r))
    }
    list(b, lapply(seq_len(k), function(i) crossprod(X * i)), 0L)
}
expect_equal(loop(4L), eager(4L))
expect_equal(loop(8L), eager(8L))
factory <- function(x) {
    g <- crossprod(x)
    function() g
}
saved <- design_fuse({
    for (i in 1:2) last <- factory(X * i)
    last
})
expect_identical(saved(), crossprod(X * 2))
## An explicitly nested block can still stream a projected product on
## each iteration, and the scope is restored after the loop.
steps <- function(x) {
    plan <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, x)
    names(plan$steps)
}
projected <- design_fuse({
    out <- list()
    for (i in 1:2) {
        out[[i]] <- design_fuse({
            d <- diag(X %*% V %*% t(X))
            list(d, steps(d))
        })
    }
    list(out, steps(diag(crossprod(X))))
})
for (answer in projected[[1L]]) {
    expect_equal(answer[[1L]], diag(X %*% V %*% t(X)))
    expect_true("stream" %in% answer[[2L]])
}
expect_true("diagonal" %in% projected[[2L]])
expect_equal(design_fuse({
    i <- 0L
    while (i < 3L) {
        i <- i + 1L
        if (i == 2L) next
        g <- crossprod(X * i)
    }
    repeat {
        g <- g + crossprod(X)
        break
    }
    list(g, diag(crossprod(X)))
}), list(crossprod(X * 3) + crossprod(X), diag(crossprod(X))))

## Shape inference follows base's NULL and axis-name conventions.
for (dn in list(NULL, list(row = NULL, col = letters[1:4]))) {
    dimnames(X) <- dn
    G <- crossprod(X)
    expect_identical(design_fuse({dimnames(solve(crossprod(X)))}), dimnames(solve(G)))
    expect_identical(design_fuse({dimnames(t(crossprod(X)))}), dimnames(t(G)))
    expect_identical(design_fuse({dimnames(crossprod(X) %*% V)}), dimnames(G %*% V))
    expect_identical(design_fuse({dimnames(V %*% crossprod(X))}), dimnames(V %*% G))
    expect_identical(design_fuse({dimnames(crossprod(X %*% V))}), dimnames(crossprod(X %*% V)))
}
dimnames(X) <- NULL
err <- tryCatch(design_fuse({crossprod(X)[999L, 1L]}), error = identity)
expect_true(inherits(err, "subscriptOutOfBoundsError"))
expect_false(is.null(conditionCall(err)))

if (requireNamespace("Matrix", quietly = TRUE)) {
    A <- Matrix::Diagonal(4)
    S <- Matrix::Matrix(round(X), sparse = TRUE)
    check_ops <- function() {
        expect_equal(design_fuse({A + crossprod(X)}), A + crossprod(X))
        expect_equal(design_fuse({crossprod(X) + A}), crossprod(X) + A)
        expect_equal(design_fuse({S * drop(X %*% b)}), S * drop(X %*% b))
        expect_equal(design_fuse({drop(X %*% b) * S}), drop(X %*% b) * S)
        expect_equal(design_fuse({S == X %*% V}), S == X %*% V)
    }
    check_ops()
    attached <- "package:Matrix" %in% search()
    suppressMessages(library(Matrix))
    check_ops()
    expect_equal(design_fuse({solve(A, crossprod(X, y))}), solve(A, crossprod(X, y)))
    expect_equal(design_fuse({solve(crossprod(X), A)}), solve(crossprod(X), A))
    plan <- design_fuse({design_explain(diag(X %*% V %*% t(X)))})
    expect_identical(tail(plan$operation, 1L), "diag")
    if (!attached) detach("package:Matrix")
}
