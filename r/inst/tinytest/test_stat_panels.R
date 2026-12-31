if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))

    ## Two complete row blocks and a short one. Factor interactions
    ## span two 16-column panels and a partial final panel.
    i <- seq_len(8193L)
    d <- data.frame(x = sin(i / 7), f = factor(i %% 19L))
    X <- design_matrix(~ x * f, d)
    M <- model.matrix(~ x * f, d)
    key <- i %% 7L
    w <- i %% 4L
    expanded <- split(rep(i, w), rep(key, w))
    ref <- t(vapply(expanded, function(rows) apply(M[rows, ], 2L, var), numeric(ncol(M))))
    colnames(ref) <- colnames(M)

    ## Include repeated and reordered columns on opposite sides of a
    ## panel boundary. Their original design column labels must survive.
    cols <- c(38L, 2:17, 38L, 1L)
    sub <- X[, cols]
    scaled <- X * d$x
    pick <- M[, cols, drop = FALSE]
    check <- function() {
        v <- design_statistic(X, "var", by = key, weights = w)
        expect_equal(v, ref, tolerance = 1e-12)
        expect_identical(design_statistic(design_matrix(M), "var", key, w), v)
        expect_equal(design_statistic(sub, "sd", key, w), sqrt(ref[, cols]), tolerance = 1e-12)
        expect_equal(design_statistic(sub, "max"), apply(pick, 2L, max))
        expect_equal(design_statistic(scaled, "min"), apply(M * d$x, 2L, min))
        v
    }
    one <- check()
    options(xtx.threads = 4L)
    expect_identical(check(), one)

    ## Formula labels differ from the underlying matrix labels.
    d$Z <- M[, 2:18]
    Z <- design_matrix(~ 0 + Z, d)
    z <- design_statistic(Z, "var", key, w)
    expect_identical(colnames(z), colnames(Z))
    expect_identical(unname(z), unname(one[, 2:18]))

    ## The native scratch limit uses one column at a time above 4096
    ## groups. Each group has one or two observations here.
    key <- (i - 1L) %% 4097L
    z <- design_statistic(sub, "nobs", key)
    expect_identical(dim(z), c(4097L, length(cols)))
    expect_equal(unname(z), matrix(as.double(tabulate(key + 1L)), 4097L, length(cols)))
    expect_identical(length(design_statistic(design_matrix(~ 0, d), "nobs")), 0L)
})
