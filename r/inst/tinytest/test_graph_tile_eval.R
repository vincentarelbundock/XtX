if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
## Output records: node, left design, right design, instruction.
gram <- function(i) c(0L, 0L, 0L, i)
score <- function(i) c(1L, 0L, -1L, i)
total <- function(i) c(2L, -1L, -1L, i)
run <- function(x, ops, inputs, results, threads = 1L) {
    .Call(XtX:::C_xtx_graph_tiles, list(x), inputs, ops, results, threads, NULL, 1L, FALSE, NULL)
}

## eta, mu, y, 1, 1 - mu, mu * (1 - mu), y - mu
ops <- c(1L,0L,2L, XtX:::the$plan$kind[["stable_expit"]],0L,-1L, 2L,0L,-1L, 2L,1L,-1L,
         4L,3L,1L, 5L,1L,4L, 4L,2L,1L)
outputs <- c(gram(5L), score(6L), total(1L))
y <- mtcars$am
for (X in list(design_matrix(~ wt, mtcars), design_matrix(~ wt + factor(cyl), mtcars))) {
    D <- as.matrix(X)
    b <- seq_len(ncol(X)) / 5
    mu <- drop(plogis(D %*% b))
    ref <- list(unname(crossprod(D, mu * (1 - mu) * D)), as.vector(crossprod(D, y - mu)), sum(mu))
    for (x in list(D, X)) {
        expect_equal(run(x, ops, list(y, 1, b), outputs), ref)
        expect_equal(run(x, ops, list(y, 1, b), c(total(1L), score(6L))), ref[c(3, 2)])
    }
}

## Signed weights and no predictor or scalar reduction.
direct <- c(2L, 0L, -1L, 2L, 1L, -1L)
w <- mtcars$gear - 4
pair <- function(x, w, y) run(x, direct, list(w, y), c(gram(0L), score(1L)))
expect_equal(pair(X, w, y), list(unname(crossprod(D, w * D)), as.vector(crossprod(D, y))))
expect_null(pair(X, w[-1L], y))
expect_null(pair(X, w, replace(y, 1, NA_real_)))
expect_equal(pair(X, w, y * 1e150)[[2L]], as.vector(crossprod(D, y * 1e150)))
expect_null(pair(X, w, y * .Machine$double.xmax))
expect_null(pair(2 * X, w, y))
expect_null(pair(D * Inf, w, y))
expect_null(run(X, ops, list(y, 1), outputs))
expect_null(run(X, ops, list(y, 1, b[-1L]), outputs))
expect_equal(run(X, ops, list(y, 1, b * 1e180), total(1L)), list(as.double(nrow(D))))
expect_null(run(X, ops, list(y, 1, rep(.Machine$double.xmax, length(b))), outputs))
expect_null(run(X, ops, list(y, 1, b), score(7L)))
expect_null(run(X, ops, list(y, 1, b), score(NA_integer_)))
expect_null(run(X, ops, list(y, 1, b), integer()))
expect_null(run(X, ops[-1L], list(y, 1, b), outputs))
expect_null(run(X, matrix(ops, ncol = 3L), list(y, 1, b), outputs))
expect_null(run(X, replace(ops, 5L, 1L), list(y, 1, b), outputs))
expect_equal(run(X, direct, list(w, y), c(score(0L), total(0L))),
             list(as.vector(crossprod(D, w)), sum(w)))

## The tile reads integer and logical leaves directly, including scalar
## literals, and rejects missing values before they enter arithmetic.
n <- 65539L
D <- cbind(1, seq(-1, 1, length.out = n))
wi <- rep_len(-1:2, n)
yi <- wi > 0L
expect_equal(pair(D, wi, yi), list(unname(crossprod(D, wi * D)), as.vector(crossprod(D, yi))))
expect_equal(pair(D, wi, y = 2L), pair(D, wi, rep(2, n)))
expect_equal(pair(D, TRUE, wi), pair(D, rep(1, n), wi))
expect_null(pair(D, wi, replace(yi, n, NA)))
expect_null(pair(D, replace(wi, n, NA_integer_), yi))
expect_null(pair(D, wi, factor(wi)))

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    M <- matrix(1, 2L, 1L)
    tiny <- 2^-1050
    selected <- function(results) run(M, c(2L, 0L, -1L), list(c(tiny, tiny)), results)
    expect_identical(selected(total(0L)), list(2 * tiny))
    expect_identical(selected(c(total(0L), score(0L), gram(0L))),
                     list(2 * tiny, 2 * tiny, matrix(2 * tiny)))
    expect_identical(selected(gram(0L)), list(matrix(2 * tiny)))

    ## Check representable tails on both sides of exp(-eta) overflow. A
    ## tolerance on the unscaled values would silently accept zero.
    for (eta in c(-709, -710, -720)) {
        z <- run(M, c(1L, 0L, 0L, XtX:::the$plan$kind[["stable_expit"]], 0L, -1L), list(eta), c(total(1L), score(1L), gram(1L)))
        ref <- 2 * exp(eta)
        expect_identical(z, list(ref, ref, matrix(ref)))
    }

    ## A numeric formula used to switch projection order when the Gram
    ## matrix was requested. Vary only the requested outputs.
    d <- data.frame(x1 = rep(1, 30), x2 = 1, x3 = 1, x4 = 1)
    X <- design_matrix(~ x1 + x2 + x3 + x4, d)
    b <- c(1, 1e16, -1e16, 0, 0)
    w <- rep(1, nrow(X))
    step <- design_prepare(function(X, b, w) {
        u <- exp(as.vector(X %*% b))
        list(rhs = crossprod(X, u), value = sum(u), G = crossprod(X, X * w))
    }, X, fixed = list(w = w))
    keys <- c("rhs", "value")
    expect_identical(step(b = b, outputs = keys), step(b = b)[keys])

    ## Ordinary R warns for invalid arithmetic.
    b <- c(-1, 0, 0, 0, 0)
    expect_warning(bad <- crossprod(X, sqrt(X %*% b)), "NaNs produced")
    expect_true(all(is.nan(bad)))
})

## Cancellation must preserve the residual for each selected result.
local({
    x <- matrix(2^c(319, 320, 320), 3L)
    w <- c(2^-332, -2^-334, 2^-600)
    u <- c(2^-332, -2^-333, 2^-600)
    outputs <- list(score(0L), gram(1L), total(1L))
    ref <- list(2^-280, matrix(2^40), sum(w))
    for (keep in list(1:3, 2:3, c(1, 3))) {
        z <- run(x, direct, list(u, w), unlist(outputs[keep]))
        expect_identical(z, ref[keep])
    }
})

local({
    M <- matrix(0, 100001L, 5L)
    ii <- seq.int(1L, nrow(M), by = 25000L)
    M[ii, ] <- diag(5)
    w <- numeric(nrow(M))
    w[ii] <- c(2^-1074, 2^-332, 2^-500, 2^332, -2^-770)
    for (threads in c(1L, 4L)) {
        z <- run(M, c(2L, 0L, -1L), list(w), c(score(0L), gram(0L)), threads)
        expect_identical(z, list(w[ii], diag(w[ii])))
    }
})

## Inspect the selected reductions and check each result against dense algebra.
local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    bind <- design_compile(function(X, b) {
        w <- exp(drop(X %*% b))
        list(gram = crossprod(X, X * w), score = crossprod(X, w), total = sum(w))
    })
    kinds <- c(gram = "crossprod", score = "transpose", total = "sum")
    d <- data.frame(x = seq(-1, 2, length.out = 37L), f = factor(rep_len(letters[1:3], 37L)))
    for (X in list(design_matrix(cbind(1, d$x)), design_matrix(~ x + f, d))) {
        M <- as.matrix(X)
        b <- seq(-0.2, 0.3, length.out = ncol(M))
        y <- as.vector(exp(M %*% b))
        ref <- list(gram = crossprod(M, M * y), score = as.vector(crossprod(M, y)), total = sum(y))
        step <- bind(X)
        for (mask in 1:7) {
            keys <- names(ref)[as.logical(intToBits(mask)[1:3])]
            expect_identical(design_explain(step, keys)$reductions, kinds[keys])
            got <- step(b = b, outputs = keys)
            expect_identical(names(got), keys)
            for (key in keys) {
                expect_identical(dim(got[[key]]), dim(ref[[key]]))
                expect_equal(unname(got[[key]]), unname(ref[[key]]), tolerance = 1e-12)
            }
        }
    }
})
