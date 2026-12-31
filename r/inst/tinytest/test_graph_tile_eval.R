if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
run <- XtX:::xtx_graph_tile_eval

## eta, mu, y, 1, 1 - mu, mu * (1 - mu), y - mu
ops <- c(1L,-1L,-1L, 15L,0L,-1L, 2L,0L,-1L, 2L,1L,-1L,
         4L,3L,1L, 5L,1L,4L, 4L,2L,1L)
roots <- c(6L, 5L, 1L)
y <- mtcars$am
for (X in list(design_matrix(~ wt, mtcars), design_matrix(~ wt + factor(cyl), mtcars))) {
    D <- as.matrix(X)
    b <- seq_len(ncol(X)) / 5
    mu <- drop(plogis(D %*% b))
    ref <- list(gram = unname(crossprod(D, mu * (1 - mu) * D)),
                rhs = unname(crossprod(D, y - mu)), value = sum(mu))
    for (x in list(D, X)) {
        expect_equal(run(x, b, ops, list(y, 1), roots), ref)
        expect_equal(run(x, b, ops, list(y, 1), c(6L, -1L, 1L)),
                     list(gram = NULL, rhs = ref$rhs, value = ref$value))
    }
}

## Signed weights and no predictor or scalar reduction.
direct <- c(2L, 0L, -1L, 2L, 1L, -1L)
w <- mtcars$gear - 4
pair <- function(x, w, y) run(x, NULL, direct, list(w, y), c(1L, 0L, -1L))
expect_equal(pair(X, w, y), list(gram = unname(crossprod(D, w * D)),
                                  rhs = unname(crossprod(D, y)), value = NULL))
expect_null(pair(X, w[-1L], y))
expect_null(pair(X, w, replace(y, 1, NA_real_)))
expect_null(pair(X, w, y * 1e150))
expect_null(pair(2 * X, w, y))
expect_null(pair(D * Inf, w, y))
expect_null(run(X, NULL, ops, list(y, 1), roots))
expect_null(run(X, b[-1L], ops, list(y, 1), roots))
expect_null(run(X, b * 1e180, ops, list(y, 1), roots))
expect_null(run(X, b, ops, list(y, 1), c(7L, 5L, 1L)))
expect_null(run(X, b, ops, list(y, 1), c(NA_integer_, 5L, 1L)))
expect_null(run(X, b, ops, list(y, 1), rep(-1L, 3L)))
expect_null(run(X, b, ops[-1L], list(y, 1), roots))
expect_null(run(X, b, matrix(ops, ncol = 3L), list(y, 1), roots))
expect_null(run(X, b, replace(ops, 5L, 1L), list(y, 1), roots))
expect_equal(run(X, NULL, direct, list(w, y), c(0L, -1L, 0L)),
             list(gram = NULL, rhs = unname(crossprod(D, w)), value = sum(w)))

## The tile reads integer and logical leaves directly, including scalar
## literals, and rejects missing values before they enter arithmetic.
n <- 65539L
D <- cbind(1, seq(-1, 1, length.out = n))
wi <- rep_len(-1:2, n)
yi <- wi > 0L
expect_equal(pair(D, wi, yi), list(gram = unname(crossprod(D, wi * D)),
                                    rhs = unname(crossprod(D, yi)), value = NULL))
expect_equal(pair(D, wi, y = 2L), pair(D, wi, rep(2, n)))
expect_equal(pair(D, TRUE, wi), pair(D, rep(1, n), wi))
expect_null(pair(D, wi, replace(yi, n, NA)))
expect_null(pair(D, replace(wi, n, NA_integer_), yi))
expect_null(pair(D, wi, factor(wi)))

local({
    old <- options(xtx.threads = 1L, xtx.graph_tiles = TRUE)
    on.exit(options(old))

    ## A subnormal shared by all three roots needs scaled products but
    ## must enter the sum unchanged. A sum alone needs no product storage.
    M <- matrix(1, 2L, 1L)
    tiny <- 2^-1050
    selected <- function(roots) {
        .Call(XtX:::C_xtx_graph_tiles, M, NULL, c(2L, 0L, -1L),
              list(c(tiny, tiny)), roots, nrow(M), 1L)
    }
    expect_identical(selected(c(-1L, -1L, 0L)), list(value = 2 * tiny))
    expect_identical(selected(c(0L, 0L, 0L)),
                     list(value = 2 * tiny, gradient = 2 * tiny, info = matrix(2 * tiny)))
    expect_identical(selected(c(-1L, 0L, -1L))$info, matrix(2 * tiny))

    ## Compare with the host on both sides of exp(-eta) overflow. A
    ## tolerance on the unscaled values would silently accept zero.
    for (eta in c(-709, -710, -720)) {
        z <- run(M, eta, c(1L, -1L, -1L, 15L, 0L, -1L), list(), c(1L, 1L, 1L))
        ref <- 2 * stats::plogis(eta)
        expect_identical(z$value, ref)
        expect_identical(z$rhs, matrix(ref))
        expect_identical(z$gram, matrix(ref))
    }

    ## A numeric formula used to switch projection order when the Gram
    ## matrix was requested. Confirm both blocks actually ran the tile.
    d <- data.frame(x1 = rep(1, 30), x2 = 1, x3 = 1, x4 = 1)
    X <- design_matrix(~ x1 + x2 + x3 + x4, d)
    b <- c(1, 1e16, -1e16, 0, 0)
    w <- rep(1, nrow(X))
    both <- function(gram) design_fuse({
        u <- exp(X %*% b)
        rhs <- crossprod(X, u)
        value <- sum(u)
        ans <- if (gram) list(rhs = rhs, value = value, G = crossprod(X, X * w)) else list(rhs = rhs, value = value)
        plan <- design_explain(ans, analyze = TRUE)
        stopifnot("tiled row expressions" %in% plan$optimizations)
        ans
    })
    expect_identical(both(FALSE), both(TRUE)[c("rhs", "value")])

    ## Invalid arithmetic still falls back to ordinary R, with its warning.
    b <- c(-1, 0, 0, 0, 0)
    expect_warning(bad <- design_fuse({ crossprod(X, sqrt(X %*% b)) }), "NaNs produced")
    expect_true(all(is.nan(bad)))
})

## Tiny signed multipliers can cancel ordinary ones. Keep them together
## when a single power of two puts the whole product in range.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    x <- matrix(2^c(319, 320, 320), 3L)
    w <- c(2^-332, -2^-334, 2^-600)
    u <- c(2^-332, -2^-333, 2^-600)
    for (roots in list(c(0L, 1L, 1L), c(-1L, 1L, 1L), c(0L, -1L, 1L))) {
        z <- run(x, NULL, direct, list(u, w), roots)
        if (roots[1] >= 0L) expect_identical(z$rhs, matrix(2^-280))
        if (roots[2] >= 0L) expect_identical(z$gram, matrix(2^40))
        expect_identical(z$value, sum(w))
    }
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    M <- matrix(0, 100001L, 5L)
    ii <- seq.int(1L, nrow(M), by = 25000L)
    M[ii, ] <- diag(5)
    w <- numeric(nrow(M))
    w[ii] <- c(2^-1074, 2^-332, 2^-500, 2^332, -2^-770)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        z <- run(M, NULL, c(2L, 0L, -1L), list(w), c(0L, 0L, -1L))
        expect_identical(z$rhs, matrix(w[ii]))
        expect_identical(z$gram, diag(w[ii]))
    }
})

## Record only the requested reductions. Check both the roots of the
## planned pass and whether that pass ran without a host fallback.
local({
    old <- options(xtx.threads = 1L, xtx.graph_tiles = TRUE)
    on.exit(options(old))
    tile_roots <- function(ans) {
        steps <- XtX:::xtx_plan_request(XtX:::xtx_graph_context$current, ans)$steps
        lapply(unname(steps[names(steps) == "rows"]), function(s) c("gram", "score", "total")[s[1:3] >= 0L])
    }
    d <- data.frame(x = seq(-1, 2, length.out = 37L), f = factor(rep_len(letters[1:3], 37L)))
    for (X in list(design_matrix(cbind(1, d$x)), design_matrix(~ x + f, d))) {
        M <- as.matrix(X)
        b <- seq(-0.2, 0.3, length.out = ncol(M))
        y <- as.vector(exp(M %*% b))
        ref <- list(gram = crossprod(M, M * y), score = crossprod(M, y), total = sum(y))
        for (mask in 1:7) {
            keys <- names(ref)[as.logical(intToBits(mask)[1:3])]
            got <- design_fuse({
                w <- exp(X %*% b)
                ans <- list()
                if ("gram" %in% keys) ans$gram <- crossprod(X, X * w)
                if ("score" %in% keys) ans$score <- crossprod(X, w)
                if ("total" %in% keys) ans$total <- sum(w)
                roots <- tile_roots(ans)
                plan <- design_explain(ans, analyze = TRUE)
                stopifnot(identical(roots, list(keys)), "tiled row expressions" %in% plan$optimizations)
                ans
            })
            expect_identical(names(got), keys)
            for (key in keys) {
                expect_identical(dim(got[[key]]), dim(ref[[key]]))
                expect_equal(unname(got[[key]]), unname(ref[[key]]), tolerance = 1e-12)
            }
        }
    }
})
