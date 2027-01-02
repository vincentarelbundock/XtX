if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    restore <- function(x) unserialize(serialize(x, NULL))
    seed <- function() get0(".Random.seed", envir = globalenv(), inherits = FALSE)
    before <- seed()
    d <- data.frame(x = c(2, 3, 5, 7))
    M <- matrix(d$x, ncol = 1L)
    key <- c(1L, 1L, 2L, 2L)
    bind <- design_compile(function(X, u) list(s = crossprod(X, u)), coefficients = NULL, rows = "u")
    for (X in list(design_matrix(M), design_matrix(~ 0 + x, d))) {
        # Save independently, before any operation asks for row identity.
        copy <- restore(X)
        g <- restore(design_groups(X, key))
        expect_equal(as.vector(design_statistic(copy, "sum", by = g)), c(5, 12))
        reverse <- copy[4:1, ]
        expect_error(design_statistic(reverse, "sum", by = g), "row selections")
        expect_error(bind(restore(design_own(reverse)), by = g), "row selections")

        # The same saved view stays compatible. A separate selection,
        # even one containing the same set of rows, is a different view.
        h <- restore(design_groups(reverse, key))
        expect_equal(as.vector(bind(restore(reverse), by = h)(u = rep(1, 4))$s), c(12, 5))
        expect_error(bind(X, by = h), "row selections")
        expect_error(bind(X[c(2, 1, 3, 4), ], by = h), "row selections")
        expect_equal(as.vector(design_statistic(design_matrix(M), "sum", by = h)), c(5, 12))
    }
    expect_identical(seed(), before)
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    m <- cbind(x = c(1, 2, 3, 4), z = c(5, 6, 7, 8))
    a <- design_matrix(m)
    b <- design_matrix(2 * m)
    key <- c(1L, 1L, 2L, 2L)
    ga <- design_groups(a, key)
    gb <- design_groups(b, key)
    backwards <- design_groups(a[4:1, ], key)
    bind <- design_compile(function(X, u) list(s = crossprod(X, u)), coefficients = NULL, rows = "u")
    sums <- function(x, g) as.vector(design_statistic(x, "sum", by = g))

    # Materializing columns does not create a new row order.
    one <- cbind(a[, 1L], added = m[, 2L])
    expect_equal(as.vector(as.matrix(one)), as.vector(m))
    for (x in list(one, cbind(a[, 1L], a[, 2L]), a[, 1L] + a[, 2L], a[, 1L] - a[, 2L])) {
        expect_identical(XtX:::xtx_row_alignment(x), XtX:::xtx_row_alignment(a))
        expect_error(bind(x, by = backwards), "row selections")
        expect_equal(sums(x, ga), as.vector(rowsum(as.matrix(x), key)))
    }

    # Independent designs align by position. Retain both sources when
    # selecting rows so that either original grouping detects a mismatch.
    ab <- cbind(a[, 1L], b[, 2L])
    for (g in list(ga, gb)) {
        expect_equal(sums(ab, g), c(3, 7, 22, 30))
        expect_error(bind(ab[4:1, ], by = g), "row selections")
    }
    expect_error(bind(a[, 1L] + b[4:1, 2L], by = gb), "row selections")

    # Group-to-group comparisons use all contributing views, in any order.
    gab <- design_groups(ab, key)
    gba <- design_groups(cbind(b[, 2L], a[, 1L]), key)
    expect_equal(as.vector(as.matrix(crossprod(gab, gba))), c(2, 0, 0, 2))
    expect_true(design_statistic(gab, "nested", by = design_groups(b + a, key)))
    expect_error(crossprod(gab, ga), "different designs")
    expect_error(crossprod(gab, design_groups(a + b[4:1, ], key)), "row selections")
    expect_equal(sums(ab, key), sums(ab, gab))

    # A gather must keep overlapping views shared and conflicting views distinct.
    together <- (ab + a)[4:1, ]
    expect_equal(sums(together, design_groups(together, key)), c(14, 6, 45, 33))
    conflict <- cbind(a[, 1L], a[4:1, 2L])[4:1, ]
    expect_error(sums(conflict, design_groups(m, key)), "row selections")
    for (stat in c("sum", "mean", "min", "var", "nobs")) {
        expect_error(design_statistic(conflict, stat, by = key), "row selections")
    }
    expect_error(design_statistic(conflict[, 2L], "sd", by = key), "row selections")
    expect_error(design_statistic(a + a[4:1, ], "mean", by = key, weights = rep(1, 4)), "row selections")
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    same <- function(x, y) .Call(XtX:::C_xtx_same_storage, list(x), list(y))
    raw_codes <- function(g) XtX:::xtx_membership(g, native = TRUE)
    owner <- function(g) unclass(g)$codes
    d <- data.frame(x = c(3, 5, -1, 2, 8),
                    f = factor(c("b", "c", "c", "a", "b"), levels = c("c", "a", "b")))
    X <- design_matrix(~ x * f, d)
    g <- design_groups(X, "f")
    codes <- c(3L, 1L, 1L, 2L, 3L)
    expect_true(same(raw_codes(g), XtX:::xtx_vars(X)$f))
    expect_identical(typeof(owner(g)), "externalptr")
    for (v in list(g$codes, g[[1L]], g[["codes"]], g["codes"]$codes)) {
        expect_identical(v, codes)
        expect_false(same(v, raw_codes(g)))
    }
    counts <- XtX:::xtx_membership_counts(g)
    expect_true(same(counts, XtX:::xtx_membership_counts(g)))
    expect_false(same(counts, design_statistic(g, "counts")))
    expect_identical(counts, c(2L, 1L, 2L))
    expect_equal(as.vector(design_statistic(d$x, "mean", by = g)), c(2, 2, 5.5))
    expect_equal(as.vector(g %*% c(11, 7, 3)), c(3, 11, 11, 7, 3))

    bind <- design_compile(function(X, u) list(s = crossprod(X, u)), coefficients = NULL, rows = "u")
    M <- matrix(d$x, ncol = 1L)
    a <- bind(M, by = g)
    b <- bind(M, by = g)
    expect_true(same(owner(g), environment(a)$data$by$codes))
    expect_true(same(owner(g), environment(b)$data$by$codes))
    want <- list(keys = c("c", "a", "b"), s = matrix(c(4, 2, 11), ncol = 1L))
    expect_equal(a(u = rep(1, 5)), want)
    expect_equal(unserialize(serialize(b, NULL))(u = rep(1, 5)), want)

    # A restoration or replacement cannot inherit a previous validation.
    restored <- unserialize(serialize(g, NULL))
    rebound <- bind(M, by = restored)
    expect_false(same(owner(restored), environment(rebound)$data$by$codes))
    expect_equal(rebound(u = rep(1, 5)), want)
    g$codes[] <- 1L
    expect_identical(unname(design_statistic(g, "counts")), c(5L, 0L, 0L))
    expect_equal(a(u = rep(1, 5)), want)
    g$codes[1L] <- 4L
    expect_error(bind(M, by = g), "within 1..G")

    # Absent declared levels force recoding. Independent keys of the
    # same size have no right to the design's private column.
    Y <- X[c(5L, 3L, 1L, 3L), ]
    h <- design_groups(Y, "f")
    expect_identical(h$codes, c(2L, 1L, 2L, 1L))
    expect_false(same(raw_codes(h), XtX:::xtx_vars(Y)$f))
    expect_false(same(raw_codes(design_groups(X, d$f)), XtX:::xtx_vars(X)$f))
    matched <- design_groups(X, "f", levels = data.frame(f = c("b", "a", "unused", "c")))
    expect_identical(unname(design_statistic(matched, "counts")), c(2L, 1L, 0L, 2L))
    expect_true(same(XtX:::xtx_membership_counts(matched), XtX:::xtx_membership_counts(matched)))
    missing <- design_groups(X, "f", levels = data.frame(f = c("a", "c")))
    expect_equal(as.vector(missing %*% c(2, 5)), c(NA, 5, 5, 2, NA))
    expect_error(bind(M, by = missing), "no level")
})
