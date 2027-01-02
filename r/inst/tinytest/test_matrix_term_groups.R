if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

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
        ## The two large opposing terms are in the same group. Cancel
        ## them analytically before computing the dense references. They
        ## leave a second-order error.
        M[c(1, 2047), 1L] <- 0
        refs <- lapply(seq_len(4L), function(k) M[g$codes == k, , drop = FALSE])
        for (threads in c(1L, 4L)) {
            options(xtx.threads = threads)
            S <- design_statistic(D, "sum", by = g)
            expect_identical(dimnames(S), list(c("2", "0", "1", "9"), colnames(M)))
            for (k in seq_along(refs)) {
                ## (the 8 units are those of the reference)
                mass <- colSums(abs(refs[[k]]))
                expect_true(within_contract(unname(S[k, ]), unname(colSums(refs[[k]])), mass, 8, n = nrow(M), largest = 1e16))
            }
            expect_identical(design_statistic(D, "mean", by = g), S / tabulate(g$codes, 4L))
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

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    n <- 65538L
    g <- rep(1:3, n / 3L)
    u <- numeric(n)
    u[c(1:3, 4:6, (n - 2L):n)] <- c(1e20, 1e20, 1e20, 1, -3, 2, -1e20, -1e20, -1e20)
    d <- data.frame(key = g)
    d$Z <- matrix(rep(c(1, 2, -1, 4), each = n), n)
    X <- design_matrix(~ 0 + Z, d)
    score <- function(X, u) list(s = crossprod(X, u), total = sum(u))
    step <- design_compile(score, coefficients = NULL, rows = "u")(list(X = X), by = g)
    expected <- outer(c(1, -3, 2), c(1, 2, -1, 4))
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        expect_identical(unname(design_statistic(X, "sum", by = g, weights = u)), expected)
        expect_identical(unname(step(u = u)$s), expected)
        expect_identical(unname(step(u = u, outputs = "s")$s), expected)
        expect_identical(as.vector(crossprod(X, matrix(u, n))), colSums(expected))
    }
})
