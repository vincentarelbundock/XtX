if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE, contrasts = c("contr.treatment", "contr.poly"))
    on.exit(options(old))
    a <- 2^60
    d <- data.frame(x = c(a, 1, -a, 3, 4, -2), f = factor(c("a", "b", "c", "a", "b", "c")))
    key <- rep(c("z", "a"), each = 3L)
    w <- c(1, 1, 1, -1, 2, 2)
    j <- c(6L, 2L, 1L, 6L, 4L)
    ca <- list(f = cbind(c(0.25, 1, -0.5), c(-0.125, 0, 2)))
    M <- model.matrix(~ x * f, d, contrasts.arg = ca)
    D <- design_matrix(~ x * f, d, contrasts.arg = ca)
    g <- design_groups(D, data.frame(key), levels = data.frame(key = c("a", "empty", "z")))
    h <- design_groups(D[, j], "f")
    sets <- list(by_key = g, by_factor = h, again = g)
    expect_identical(names(design_statistic(D[, j], by = sets[1:2])), names(sets)[1:2])

    ## Interleaved and repeated columns must keep the full product's
    ## values and labels, even through a general contrast or a row scale.
    for (X in list(D, design_matrix(~ x * f, d), design_matrix(M),
                   design_matrix(~ 0 + M, list(M = M)), (w * D - D) * 2, w * design_matrix(M))) {
        for (k in list(j, 2L)) {
            Y <- X[, k]
            expect_identical(rowsum(Y, key, reorder = FALSE), rowsum(X, key, reorder = FALSE)[, k, drop = FALSE])
            for (stat in c("sum", "mean")) {
                expect_identical(design_statistic(Y, stat, key), design_statistic(X, stat, key)[, k, drop = FALSE])
                ref <- lapply(design_statistic(X, stat, sets), function(z) z[, k, drop = FALSE])
                expect_identical(design_statistic(Y, stat, sets), ref)
                expect_identical(design_statistic(Y, stat, g, w), design_statistic(X, stat, g, w)[, k, drop = FALSE])
            }
        }
        expect_identical(dim(rowsum(X[, integer()], key)), c(2L, 0L))
        expect_identical(dim(rowsum(X[integer(), j], integer())), c(0L, length(j)))
    }

    ## The unit between opposing large terms survives every spelling.
    expect_identical(unname(rowsum(D[, 2L], key)["z", 1L]), 1)
    expect_identical(unname(design_statistic(D[, 2L], "mean", key)["z", 1L]), 1 / 3)
    expect_identical(unname(crossprod(g, D[, 2L])["z", 1L]), 1)
    expect_identical(crossprod(g * w, D[, j]), crossprod(g * w, D)[, j])

    ## Omitted missing values do not spread. Repair a missing cell without
    ## replacing the checked residual of another group in the same column.
    Z <- cbind(u = c(a, 1, -a, NA_real_, 1, 2), v = c(1, 2, 3, NaN, 2, 1), z = 1:6)
    k <- c(2L, 1L, 2L)
    for (X in list(design_matrix(Z), design_matrix(~ 0 + Z, list(Z = Z), na.action = stats::na.pass))) {
        ref <- rowsum(Z, key)
        colnames(ref) <- colnames(X)
        ref["z", 1L] <- 1
        expect_identical(rowsum(X[, k], key), ref[, k])
        expect_identical(rowsum(X[, 3L], key), ref[, 3L, drop = FALSE])
        got <- design_statistic(X[, k], by = key, weights = w)
        expect_identical(is.nan(got), is.nan(ref[, k]))
        expect_identical(unname(got["a", 2L]), NA_real_)
        expect_identical(unname(got["z", 2L]), 1)
    }
    expect_error(design_statistic(D[6:1, j], by = sets), "row selections")
    expect_error(design_statistic(D[, j], by = key[-1L]), "one value per row")
    expect_error(design_statistic(D[, j], by = key, weights = w[-1L]), "one value per row")
    missing <- design_groups(D, data.frame(key), levels = data.frame(key = "z"))
    for (x in list(D[, j], M[, j], d$x)) {
        expect_error(design_statistic(x, by = list(g, missing)), "no level")
    }
})
