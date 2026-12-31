if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))
    i <- seq_len(65539L)
    d <- data.frame(y = i, key = i %% 3L)
    d$Z <- cbind(a = sin(i), b = cos(i), c = i / 7, d = i * 0.5)
    d$Z[c(1, 2047, 2050), 1L] <- c(1e16, -1e16, 1)
    for (p in c(1L, 4L)) {
        data <- d
        data$Z <- d$Z[, seq_len(p), drop = FALSE]
        D <- design_matrix(y ~ 0 + Z, data)
        M <- model.matrix(y ~ 0 + Z, data)
        g <- design_groups(D, data["key"], levels = data.frame(key = c(2L, 0L, 1L, 9L)))
        options(xtx.threads = 1L)
        ref <- design_statistic(design_matrix(M), "sum", by = g)
        expect_identical(dimnames(ref), list(c("2", "0", "1", "9"), colnames(M)))
        expect_true(all(ref[4L, ] == 0))
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            expect_identical(design_statistic(D, "sum", by = g), ref)
            expect_identical(design_statistic(D, "mean", by = g), ref / tabulate(g$codes, 4L))
            expect_true(all(is.nan(design_statistic(D, "mean", by = g)[4L, ])))
        }
    }

    ## The raw payload cannot replace a scaled formula design. The
    ## weighted score must still recover low bits lost by plain summation.
    options(xtx.threads = 1L)
    small <- data.frame(key = c(2L, 2L, 2L, 1L))
    small$Z <- cbind(a = rep(1, 4), b = rep(2, 4))
    D <- design_matrix(~ 0 + Z, small)
    w <- c(1e20, 1, -1e20, 3)
    g <- design_groups(D, small["key"])
    expected <- outer(as.double(ifelse(g$levels$key == 2L, 1, 3)), c(1, 2))
    expect_identical(unname(design_statistic(D, "sum", g, w)), expected)
    expect_identical(unname(design_statistic(D * w, "sum", g)), expected)
    small$Z[1, 2] <- NA_real_
    D <- design_matrix(~ 0 + Z, small, na.action = na.pass)
    M <- model.matrix(~ 0 + Z, model.frame(~ 0 + Z, small, na.action = na.pass))
    expect_identical(design_statistic(D, "sum", small$key), rowsum(M, small$key))
    expect_error(design_statistic(D, "mean", c(2L, NA_integer_, 2L, 1L)), "missing values")
    missing <- design_groups(D, small["key"], levels = data.frame(key = 2L))
    expect_error(design_statistic(D, "mean", missing), "no level")
})
