if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

## A large variance in one column must not mask errors in another.
## Check labels, missing groups and zero variance exactly.
check_moments <- function(got, want, tol = 1e-12) {
    expect_identical(is.na(got), is.na(want))
    expect_false(any(is.nan(got)))
    keep <- !is.na(want)
    expect_true(all(abs(got[keep] - want[keep]) <= tol * abs(want[keep])))
}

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
    ## Allow rounding in both passes over up to 1,800 expanded rows.
    raw <- M
    raw[w == 0, ] <- NA_real_
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        v <- design_statistic(X, "var", by = key, weights = w)
        check_moments(v, ref)
        expect_identical(design_statistic(X, "var", key, w), v)
        check_moments(design_statistic(design_matrix(M), "var", key, w), ref)
        check_moments(design_statistic(raw, "var", key, w), ref)
        check_moments(design_statistic(sub, "sd", key, w), sqrt(ref[, cols]))
        expect_equal(design_statistic(sub, "max"), apply(pick, 2L, max))
        expect_equal(design_statistic(scaled, "min"), apply(M * d$x, 2L, min))
    }

    ## Formula labels differ from the underlying matrix labels.
    d$Z <- M[, 2:18]
    Z <- design_matrix(~ 0 + Z, d)
    want <- ref[, 2:18]
    colnames(want) <- colnames(Z)
    check_moments(design_statistic(Z, "var", key, w), want)

    ## The native scratch limit uses one column at a time above 4096
    ## groups. Each group has one or two observations here.
    key <- (i - 1L) %% 4097L
    z <- design_statistic(sub, "nobs", key)
    expect_identical(dim(z), c(4097L, length(cols)))
    expect_equal(unname(z), matrix(as.double(tabulate(key + 1L)), 4097L, length(cols)))
    expect_identical(length(design_statistic(design_matrix(~ 0, d), "nobs")), 0L)
})

## Two-pass moments from compressed indicator and varying slope columns.
## The singleton and absent groups have no sample variance. A group with
## only one level uses the first active value to center the large offset.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    i <- 0:8194
    g <- c(rep(1:2, each = 4097L), 3L)
    d <- data.frame(x = 2^48 + (i %% 5L), f = factor(ifelse(g == 1L, 2L, i %% 7L)))
    X <- design_matrix(~ x * f, d)
    M <- model.matrix(~ x * f, d)
    ## Subtract an exact integer offset before base R computes the mean.
    variance <- function(m) apply(m, 2L, function(x) var(x - x[1L]))
    grouped <- t(vapply(1:4, function(k) variance(M[g == k, , drop = FALSE]), numeric(ncol(M))))
    total <- variance(M)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        for (stat in c("var", "sd")) {
            want <- unname(if (stat == "var") grouped else sqrt(grouped))
            overall <- if (stat == "var") total else sqrt(total)
            for (input in list(X, M)) {
                got <- XtX:::xtx_group_stat_kernel(input, g, 4L, stat)
                check_moments(got, want, 1e-14)
                check_moments(unname(design_statistic(input, stat, by = g)), want[1:3, ], 1e-14)
                check_moments(design_statistic(input, stat), overall, 1e-14)
            }
        }
    }
    ## A single one among n zeros and ones has sample variance 1/n.
    rare <- design_matrix(~ 0 + f, data.frame(f = factor(i == 0)))
    expect_equal(unname(design_statistic(rare, "var")), rep(1 / length(i), 2L), tolerance = 1e-15)
})
