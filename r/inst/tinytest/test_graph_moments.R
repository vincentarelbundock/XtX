if (!at_home()) exit_file("at home only")
library(XtX)
D <- design_matrix(~ wt + hp + factor(cyl), mtcars)
X <- as.matrix(D)
Y <- cbind(mpg = mtcars$mpg, hp = mtcars$hp)
w <- (mtcars$gear - 4) / 2
W <- w * D
ref <- list(crossprod(X, w * X), crossprod(X, w * Y), crossprod(X), crossprod(X, Y))

## Verify that repeated products, including equivalent scales on either
## side, consume just one augmented Gram for each weight regime.
got <- design_fuse({
    list(crossprod(D, weights = w), crossprod(w * D, Y), crossprod(D), crossprod(D, Y),
         crossprod(D, D * w), crossprod(W, Y), crossprod(D, D), crossprod(x = D, y = Y))
})
expect_equal(got, c(ref, ref))
paired <- function(...) XtX:::xtx_graph_pairs(list(...))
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
expect_identical(design_fuse({
    paired(crossprod(D), crossprod(D, Y * 1e100), crossprod(D, Y * NA_real_))
}), rep(FALSE, 3L))
expect_identical(design_fuse({
    paired(crossprod(D), crossprod(D, matrix(1, nrow(X), 1000L)))
}), rep(FALSE, 2L))

## A preweighted RHS is independent of the Gram's scale.
expect_identical(design_fuse({
    paired(crossprod(D, weights = w), crossprod(D, w * Y))
}), c(TRUE, TRUE))
expect_equal(design_fuse({list(crossprod(D, weights = w), crossprod(D, -w * Y))}),
             list(ref[[1L]], -ref[[2L]]))
