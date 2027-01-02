library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))

    M <- cbind(a = c(1L, 1L, 1L, 2L, -3L), b = c(1L, 0L, 1L, NA, 1L), c = c(1L, NA, 1L, 0L, 1L))
    key <- c(20L, 20L, 20L, 10L, 10L)
    g <- design_groups(M, data.frame(key), levels = data.frame(key = c(10L, 30L, 20L)))
    w <- c(2^100, 1, -2^100, 2, 4)
    for (X in list(M, M != 0L)) {
        ## The first three rows contribute one weighted unit to column
        ## a. Column b cancels exactly and column c has a missing value.
        sums <- rbind(c(if (is.logical(X)) 2 else -1, NA, 1), c(0, 0, 0), c(3, 2, NA))
        dots <- rbind(c(if (is.logical(X)) 6 else -8, NA, 4), c(0, 0, 0), c(1, 0, NA))
        dimnames(sums) <- dimnames(dots) <- list(c("10", "30", "20"), colnames(X))
        plain <- c(a = if (is.logical(X)) 5 else 2, b = NA_real_, c = NA_real_)
        weighted <- c(a = if (is.logical(X)) 7 else -7, b = NA_real_, c = NA_real_)

        expect_identical(design_statistic(X), plain)
        expect_identical(design_statistic(X, "mean"), plain / 5)
        ## (numeric by numeric without groups: the unit is within the error)
        mass <- c(2^101, 0, 0)
        expect_true(within_contract(design_statistic(X, weights = w), weighted, mass, n = 5))
        expect_true(within_contract(design_statistic(X, "mean", weights = w), weighted / 7, mass / 7, n = 5))
        expect_true(within_contract(design_statistic(X[, 1L], weights = w), weighted[[1L]], mass[1L], n = 5))
        expect_true(within_contract(design_statistic(X[, 1L, drop = FALSE], weights = w), weighted[1L], mass[1L], n = 5))
        expect_identical(design_statistic(X, by = g), sums)
        expect_identical(design_statistic(X, "mean", by = g), sums / c(2, 0, 3))
        expect_identical(design_statistic(X, by = key, weights = w), dots[c(1, 3), ])
        expect_identical(design_statistic(X, "mean", by = g, weights = w), dots / c(6, 0, 1))
        expect_identical(dim(design_statistic(X[, integer()], by = g)), c(3L, 0L))
        expect_identical(design_statistic(X[integer(), ]), c(a = 0, b = 0, c = 0))

        ## The same unconverted source can also feed descriptive statistics.
        counts <- rbind(c(2, 1, 2), c(0, 0, 0), c(3, 3, 2))
        dimnames(counts) <- dimnames(sums)
        expect_identical(design_statistic(X, "nobs", by = g), counts)
    }

    m <- .Machine$integer.max
    expect_identical(design_statistic(matrix(c(m, m, -m, -m), 2L)), c(2 * m, -2 * m))
})

## No individual allocation should be as large as a double copy of X.
if (at_home() && isTRUE(capabilities("profmem"))) local({
    old <- options(xtx.threads = 1L)
    path <- tempfile("checked-storage-")
    on.exit({ options(old); unlink(path) })
    X <- matrix(1L, nrow = 16384L, ncol = 64L)
    g <- design_groups(X, rep_len(1:2, nrow(X)))
    w <- rep(1, nrow(X))
    utils::Rprofmem(path, threshold = 8 * length(X) - 1)
    got <- tryCatch(design_statistic(X, "mean", by = g, weights = w), finally = utils::Rprofmem(NULL))
    expect_true(all(got == 1))
    expect_false(any(grepl("^[0-9]+", readLines(path))))
})
