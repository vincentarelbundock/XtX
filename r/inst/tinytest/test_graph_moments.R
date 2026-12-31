if (!at_home()) exit_file("at home only")
library(XtX)
D <- design_matrix(~ wt + hp + factor(cyl), mtcars)
X <- as.matrix(D)
Y <- cbind(mpg = mtcars$mpg, hp = mtcars$hp)
w <- (mtcars$gear - 4) / 2
W <- w * D
ref <- list(crossprod(X, w * X), crossprod(X, w * Y), crossprod(X), crossprod(X, Y))

## Verify that repeated products, including equivalent scales on either
## side, share one Gram for each weight regime.
got <- design_fuse({
    list(crossprod(D, weights = w), crossprod(w * D, Y), crossprod(D), crossprod(D, Y),
         crossprod(D, D * w), crossprod(W, Y), crossprod(D, D), crossprod(x = D, y = Y))
})
expect_equal(got, c(ref, ref))
paired <- function(...) {
    x <- list(...)
    graph <- XtX:::xtx_graph_context$current
    steps <- XtX:::xtx_plan_request(graph, x)$steps
    ids <- unlist(lapply(steps[names(steps) == "gram"], function(s) c(s[1L], s[-(1:3)][c(TRUE, FALSE, FALSE)])))
    copies <- unlist(lapply(steps[names(steps) == "copy"], `[`, 1L))
    (XtX:::xtx_graph_refs(x, graph) - 1L) %in% c(ids, copies)
}
expect_identical(design_fuse({
    paired(crossprod(D, W), crossprod(W, Y), crossprod(D, weights = w), crossprod(W, D),
           crossprod(D), crossprod(D, Y), crossprod(D, weights = -w))
}), c(rep(TRUE, 6L), FALSE))

## A response produced by the graph has its own Gram in the same block.
B <- matrix(seq_len(ncol(D) * 2L) / 100, ncol(D))
Z <- unname(X %*% B)
got <- design_fuse({
    z <- D %*% B
    list(crossprod(D), crossprod(D, z), crossprod(z), crossprod(D, w * D),
         crossprod(w * D, z), crossprod(z, w * z))
})
expect_equal(got, list(crossprod(X), crossprod(X, Z), crossprod(Z), ref[[1L]],
                       crossprod(X, w * Z), crossprod(Z, w * Z)))
expect_identical(design_fuse({
    z <- D %*% B
    design_compute(z)
    paired(crossprod(D), crossprod(D, z), crossprod(z), crossprod(D, W),
           crossprod(W, z), crossprod(z, w * z))
}), rep(TRUE, 6L))

## A consumed row product, integer responses and a materialized weighted
## response keep their original dimensions and labels.
Yi <- matrix(seq_len(2L * nrow(X)), ncol = 2L, dimnames = dimnames(Y))
expect_equal(design_fuse({list(crossprod(D), crossprod(D, Yi))}),
             list(ref[[3L]], crossprod(X, Yi)))
expect_equal(design_fuse({list(crossprod(D, w * D), crossprod(D, w * Y))}), ref[1:2])
expect_equal(design_fuse({list(crossprod(D, weights = w), crossprod(-w * D, Y))}),
             list(ref[[1L]], -ref[[2L]]))
expect_error(design_fuse({list(crossprod(D, weights = w), crossprod(D, Y, weights = w))}),
             "goes with the Gram")
expect_error(design_fuse({list(crossprod(D), crossprod(D, Y[-1L, ]))}))
## The kernel refuses values out of its range: the products run apart.
expect_equal(design_fuse({list(crossprod(D), crossprod(D, Y * 1e100), crossprod(D, Y * NA_real_))}),
             list(ref[[3L]], ref[[4L]] * 1e100, ref[[4L]] * NA_real_))
## Responses wider than the design share its moments without a response square.
wide <- matrix(as.double(seq_len(nrow(X) * 64L)), nrow(X))
colnames(wide) <- paste0("z", seq_len(ncol(wide)))
expect_identical(design_fuse({
    paired(crossprod(D), crossprod(D, wide), crossprod(D, mtcars$mpg))
}), rep(TRUE, 3L))
expect_equal(design_fuse({
    list(crossprod(D), crossprod(D, wide), crossprod(D, mtcars$mpg), crossprod(D, wide))
}), list(crossprod(X), crossprod(X, wide), crossprod(X, mtcars$mpg), crossprod(X, wide)))
## An explicitly requested square can share the step even for wide responses.
Bw <- matrix(seq_len(ncol(D) * 12L) / 100, ncol(D))
Zw <- unname(X %*% Bw)
expect_equal(design_fuse({
    z <- D %*% Bw
    list(crossprod(D), crossprod(D, z), crossprod(z),
         crossprod(D, weights = w), crossprod(w * D, z), crossprod(z, w * z))
}), list(crossprod(X), crossprod(X, Zw), crossprod(Zw),
         crossprod(X, w * X), crossprod(X, w * Zw), crossprod(Zw, w * Zw)))
expect_identical(design_fuse({
    z <- D %*% Bw
    design_compute(z)
    paired(crossprod(D), crossprod(D, z), crossprod(z))
}), rep(TRUE, 3L))
## A late decline must leave the computed response available to all readers.
extreme <- Bw * 1e110
late <- D %*% extreme
expect_equal(design_fuse({
    z <- D %*% extreme
    list(crossprod(D), crossprod(D, z), crossprod(z))
}), list(crossprod(D), crossprod(D, late), crossprod(late)))

## A gap between response squares, reversed square requests and repeated
## readers must preserve the original operands and column names.
local({
    colnames(Bw) <- paste0("y", seq_len(ncol(Bw)))
    colnames(B) <- c("a", "b")
    a <- D %*% B
    b <- D %*% Bw
    got <- design_fuse({
        u <- D %*% B
        v <- D %*% Bw
        list(crossprod(D, weights = w), crossprod(w * D, u), crossprod(w * D, Y),
             crossprod(w * D, v), crossprod(v, w * v), crossprod(u, w * u), crossprod(v, w * v))
    })
    expect_equal(got, list(crossprod(X, w * X), crossprod(X, w * a), crossprod(X, w * Y),
                           crossprod(X, w * b), crossprod(b, w * b), crossprod(a, w * a), crossprod(b, w * b)))
    expect_identical(dimnames(got[[5L]]), list(colnames(Bw), colnames(Bw)))
    expect_identical(got[[5L]], t(got[[5L]]))
    got[[5L]][1L, 1L] <- -111
    expect_equal(got[[7L]], crossprod(b, w * b))

    ## Isolate the destination protocol. Request only the second and
    ## fourth operands, one a vector and one a named matrix.
    operands <- list(D, a, mtcars$mpg, Y, b)
    ids <- c(10L, 1L, NA_integer_, 11L, 2L, 0L, 12L, 3L, 0L, 13L, 4L, 0L,
             14L, 5L, 0L, 15L, 5L, 1L, 16L, 3L, 1L, 17L, 5L, 1L)
    step <- XtX:::xtx_step_gram(ids, function(i) operands[[i]])
    expect_identical(step[[1L]], 10:17)
    expect_equal(step[[2L]], list(crossprod(X), crossprod(X, a), crossprod(X, mtcars$mpg),
                                  crossprod(X, Y), crossprod(X, b), crossprod(b),
                                  crossprod(mtcars$mpg), crossprod(b)))
    operands[[5L]][1L, 1L] <- Inf
    expect_identical(XtX:::xtx_step_gram(ids, function(i) operands[[i]]), NULL)
})

## Reject malformed intervals before allocating any response square.
for (bad in list(c(0L, 1L), matrix(c(-1L, 1L), 2L), matrix(c(0L, NA_integer_), 2L),
                 matrix(c(0L, 2L, 1L, 1L), 2L), matrix(c(1L, 2L), 2L))) {
    expect_error(XtX:::xtx_gram_xty(D, Y, squares = bad), "invalid response range")
}

## A square starting inside the packed response spans an interrupt tile.
local({
    z <- matrix(sin(seq_len(nrow(X) * 516L)), nrow(X))
    ranges <- matrix(c(0L, 1L, 2L, 513L, 515L, 1L), 2L)
    for (wt in list(NULL, w)) {
        got <- XtX:::xtx_gram_xty(D, z, wt, squares = ranges)$squares
        for (i in seq_len(ncol(ranges))) {
            y <- z[, ranges[1L, i] + seq_len(ranges[2L, i]), drop = FALSE]
            expect_equal(got[[i]], crossprod(y, if (is.null(wt)) y else wt * y))
            expect_identical(got[[i]], t(got[[i]]))
        }
    }
})

## Oversized response workspace returns control to the separate products.
huge <- matrix(1, nrow(X), 20000L)
expect_identical(XtX:::xtx_gram_xty(D, huge), NULL)
expect_identical(XtX:::xtx_gram_xty(D, huge, squares = matrix(c(0L, ncol(huge)), 2L)), NULL)
expect_equal(design_fuse({list(crossprod(D), crossprod(D, huge))}),
             list(crossprod(X), crossprod(X, huge)))

## A response that was multiplied by the weights before is not weighted again.
expect_equal(design_fuse({list(crossprod(D, weights = w), crossprod(D, -w * Y))}),
             list(ref[[1L]], -ref[[2L]]))

## The last diagonal tile ends inside the response block. Exercise the
## rectangular tail, a partial row block, and a Gram with no dense terms.
local({
    n <- 2049L
    d <- data.frame(g = factor(rep_len(1:7, n)))
    d$x <- I(matrix(sin(seq_len(n * 513L)), n))
    z <- matrix(cos(seq_len(n * 5L)), n)
    for (form in list(~ 0 + x, ~ 0 + g)) {
        a <- design_matrix(form, d)
        for (wt in list(NULL, rep_len(c(-0.5, 1), n))) {
            pair <- XtX:::xtx_gram_xty(a, z, wt)
            expect_true(!is.null(pair))
            expect_equal(pair$xtx, crossprod(a, weights = wt))
            expect_equal(pair$xty, crossprod(a, if (is.null(wt)) z else wt * z))
        }
    }
})
