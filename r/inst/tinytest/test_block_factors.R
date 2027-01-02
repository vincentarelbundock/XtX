if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    f <- c(1L, 2L, 3L, 4L, 1L, 2L, NA_integer_)
    g <- c(1L, 2L, 2L, 1L, 2L, 1L, NA_integer_)
    x <- as.double(1:7)
    z <- x - 3
    E <- matrix(c(2, -1, 0, 3), 2L)
    axes <- list(list(codes = f, map = c(2, 1, 1, 0)), list(codes = g, encoding = E))
    D <- design_blocks(list(
        list(names = "first", codes = f),
        list(names = letters[1:8], values = list(x, z), factors = axes)
    ), valid = !is.na(f))
    A <- cbind(f == 2 | f == 3, f == 1)
    P <- cbind(x, z)
    B <- cbind(P * A[, 1], P * A[, 2])
    M <- cbind(f == 1, B * E[g, 1], B * E[g, 2])[1:6, ]
    expect_identical(colnames(D), c("first", letters[1:8]))
    expect_identical(unname(as.matrix(D)), unname(M))
    w <- c(-3, 2, 0, 1, -1, 4)
    G <- unname(crossprod(M, M * w))
    expect_identical(unname(crossprod(D, D * w)), G)
    fit <- design_prepare(function(X, w) list(G = crossprod(X, X * w)), D, coefficients = NULL, rows = "w")
    expect_identical(unname(fit(w = w)$G), G)
    j <- c(9, 1, 4, 4)
    expect_identical(unname(as.matrix(D[, j])), unname(M[, j]))

    i <- rep(1:2, 4)
    h <- rep(1:2, each = 2, times = 2)
    v <- rep(c(-1, 1), each = 4)
    both <- list(list(codes = i, positions = 1:2), list(codes = h, positions = 1:2))
    X <- design_blocks(list(list(names = letters[1:4], factors = both),
                            list(names = letters[5:8], values = list(v), factors = both)), 8)
    expect_equal(qr(X)$rank, 8L)
    expect_identical(unname(crossprod(X)), 2 * diag(8))
    f <- 1:3
    roles <- list(list(codes = f, map = c(1, 1, 2)), list(codes = f, map = c(1, 2, 2)))
    Y <- design_blocks(list(list(names = letters[1:4], factors = roles)), 3)
    ref <- diag(4)[c(1, 3, 4), ]
    expect_identical(unname(as.matrix(Y)), ref)
    expect_identical(unname(crossprod(Y)), crossprod(ref))
    expect_error(design_blocks(list(list(names = "a", factors = both)), 8), "combination")
    expect_error(design_blocks(list(list(names = "a", factors = list(list(codes = i, map = c(-1, 1))))), 8), "map")
    expect_error(design_blocks(list(list(names = "a", codes = i, factors = both)), 8), "factors")
})
