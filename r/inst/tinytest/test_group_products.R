if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))
    a <- 2^60
    x <- c(a, 1, -a, a, -3, -a)
    key <- rep(c(10L, 20L), each = 3L)
    d <- data.frame(x, f = factor(rep(c("A", "B"), each = 3L)))
    X <- design_matrix(~ x * f, d)
    M <- model.matrix(~ x * f, d)
    g <- design_groups(X, data.frame(key), levels = data.frame(key = c(20L, 30L, 10L)))
    ref <- rbind(c(3, -3, 3, -3), c(0, 0, 0, 0), c(3, 1, 0, 0))
    dimnames(ref) <- list(c("20", "30", "10"), colnames(M))
    w <- rep(c(-2, 4), each = 3L)
    scaled <- ref * c(4, 0, -2)
    j <- c(4L, 2L, 4L, 1L)

    ## The same residual survives every spelling of the grouped sum.
    one <- design_groups(matrix(x[1:3]), rep(1L, 3L))
    expect_identical(as.vector(crossprod(one, x[1:3])), 1)
    expect_identical(as.vector(design_statistic(x[1:3], "sum", by = one)), 1)
    expect_identical(rowsum(design_matrix(M), key), ref[c(3L, 1L), ])
    expect_identical(crossprod(g, "x"), ref[, "x", drop = FALSE])
    indicator <- Matrix::sparseMatrix(i = seq_along(key), j = g$codes, x = 1,
                                      dims = c(length(key), g$G))
    expect_identical(unname(crossprod(indicator, X)), unname(ref))
    expect_error(crossprod(g, X[6:1, ][, j]), "row selections")
    for (D in list(M, design_matrix(M), X)) {
        expect_identical(design_statistic(D, by = g), ref)
        expect_identical(design_statistic(D, "mean", by = g), ref / c(3, 0, 3))
        expect_identical(crossprod(g, D), ref)
        expect_identical(crossprod(g, D[, j]), ref[, j])
        expect_identical(crossprod(g, D * w), scaled)
        expect_identical(crossprod(g, (D * w)[, j]), scaled[, j])
        expect_identical(crossprod(g * w, D), scaled)
        expect_identical(crossprod(g, D + D), ref * 2)
    }

    ## Resolve exceptional cells in their own groups. The same column
    ## can have a missing value in one group and a finite residual in another.
    B <- cbind(u = c(NA_real_, 1, 1, a, -3, -a), v = c(a, 1, -a, NaN, 1, 2),
               h = c(Inf, -Inf, 0, 1, 2, Inf))
    want <- rbind(c(-3, NaN, Inf), c(0, 0, 0), c(NA_real_, 1, NaN))
    dimnames(want) <- list(rownames(ref), colnames(B))
    for (D in list(B, design_matrix(B), design_matrix(B) * 1)) {
        got <- crossprod(g, D)
        expect_identical(got, want)
        expect_identical(is.nan(got), is.nan(want))
        expect_identical(crossprod(g, D[, c(2, 1, 2)]), want[, c(2, 1, 2)])
    }

    ## A dot product retains the residual of (1 + e) * (1 - e).
    ## Explicit scaling rounds this entry to one before summation.
    e <- 2^-27
    w <- c(1 - e, 1, 1, 1, 1)
    key <- c(20L, 20L, 10L, 10L, 10L)
    M <- cbind(x = c(1 + e, -1, a, 1, -a), y = c(NaN, 1, 1, 2, 3), z = c(0, 1, NA_real_, 2, 3))
    g <- design_groups(M, data.frame(key), levels = data.frame(key = c(20L, 30L, 10L)))
    total <- rbind(c(-2^-54, NaN, 1), c(0, 0, 0), c(1, 6, NA_real_))
    dimnames(total) <- list(c("20", "30", "10"), colnames(M))
    scaled <- total
    scaled[1L, 1L] <- 0
    avg <- total / c(2 - e, 0, 3)
    j <- c(3L, 1L, 2L, 1L)
    for (D in list(M, design_matrix(M))) {
        expect_identical(design_statistic(D, by = g, weights = w), total)
        expect_identical(crossprod(w * g, D), total)
        expect_identical(crossprod(g, w * D), scaled)
        expect_identical(design_statistic((D * 2)[, j], by = g, weights = w), 2 * total[, j])
        got <- design_statistic(D, "mean", by = g, weights = w)
        expect_identical(got, avg)
        expect_identical(is.nan(got), is.nan(avg))
        expect_identical(design_statistic(D, "mean", by = key, weights = w), avg[c(3L, 1L), ])
    }
    x <- M[1:2, 1L]
    w <- w[1:2]
    X <- design_matrix(~ 0 + x, data.frame(x))
    for (D in list(x, matrix(x), X, X * 1)) {
        expect_identical(as.vector(design_statistic(D, weights = w)), -2^-54)
        expect_identical(as.vector(design_statistic(D * w)), 0)
    }
    W <- Matrix::sparseMatrix(i = 1:2, j = c(1L, 1L), x = w)
    expect_identical(as.vector(crossprod(W, X)), -2^-54)

    ## A missing weight affects only its own group. Host replay must
    ## include the weight and leave other groups' checked results intact.
    v <- c(x, 1, 1, 1, 1)
    got <- design_statistic(v, by = rep(1:3, each = 2), weights = c(w, NA_real_, 1, NaN, 1))
    expect_identical(as.vector(got), c(-2^-54, NA_real_, NaN))

    ## Only the explicit products overflow or underflow before reduction.
    m <- .Machine$double.xmax
    u <- 2^-1074
    v <- c(2, 2, 1, .5, .5)
    w <- c(m, -m, 1, u, u)
    key <- c(1, 1, 1, 2, 2)
    for (D in list(v, design_matrix(matrix(v)) * 1)) {
        expect_identical(as.vector(design_statistic(D, by = key, weights = w)), c(1, u))
        expect_identical(as.vector(design_statistic(D * w, by = key)), c(NaN, 0))
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    d <- data.frame(k = c(1, 1, 2, 2), x = c(1, 2, 4, 8), w = c(1, 3, 2, 6))
    X <- design_matrix(~ k + x + w, d)
    g <- design_groups(X, "k")
    h <- design_groups(X[4:1, ], "k")
    sets <- list(first = g, reversed = h, again = g)
    expected <- function(values) {
        m <- matrix(values, 2L, 1L, dimnames = list(c("1", "2"), "x"))
        list(first = m, reversed = m, again = m)
    }

    ## Names follow the grouping's own design, including its row order.
    for (w in list(NULL, 1, rep(1, 4))) {
        expect_identical(design_statistic("x", "sum", sets, w), expected(c(3, 12)))
    }
    expect_identical(design_statistic("x", "sum", sets, "w"), expected(c(7, 56)))
    expect_identical(design_statistic("x", "mean", sets, "w"), expected(c(7 / 4, 7)))

    ## Explicit values keep their positions even if the other input is named.
    num <- design_statistic("x", "sum", sets, matrix(d$w))
    expect_identical(as.vector(num$reversed), c(10, 20))
    num <- design_statistic(d$x, "sum", sets, "w")
    expect_identical(as.vector(num$reversed), c(20, 10))
})
