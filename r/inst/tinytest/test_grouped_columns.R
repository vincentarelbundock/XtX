if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    chunk <- XtX:::xtx_min_chunk_rows(1L)
    on.exit({
        XtX:::xtx_min_chunk_rows(chunk)
        options(old)
    })

    ## Two full interrupt budgets and a short tail in each column.
    ## Group 20 has one observation in each part. Group 30 is empty.
    n <- 2051L
    i <- seq_len(n)
    hit <- c(1L, 1025L, n)
    key <- ifelse(i %% 3L == 0L, 10L, 40L)
    key[hit] <- 20L
    keys <- c(40L, 20L, 30L, 10L)
    counts <- tabulate(match(key, keys), length(keys))
    u <- as.double(i %% 5L + 1L)
    u[hit] <- c(2, -1, 2)
    bind <- design_compile(function(X, y) list(score = crossprod(X, y), total = sum(y)),
                           coefficients = NULL, rows = "y")

    for (p in c(2L, 8L)) {
        j <- seq_len(p)
        M <- outer(i, j, function(i, j) (i * (2 * j + 1) + j) %% 17 + 1)
        colnames(M) <- paste0("x", j)
        g <- design_groups(M, data.frame(key), levels = data.frame(key = keys))
        for (cancel in c(FALSE, TRUE)) {
            M[hit, ] <- if (cancel) rbind(2^60, j, -2^60) else rbind(2, j, 3)
            ## Small integer sums are exact. Supply the residual analytically
            ## so the reference itself never loses it to cancellation.
            reference <- function(w) {
                out <- matrix(0, length(keys), p, dimnames = list(as.character(keys), colnames(M)))
                for (k in c(10L, 40L)) {
                    take <- key == k
                    out[as.character(k), ] <- colSums(M[take, , drop = FALSE] * w[take])
                }
                out["20", ] <- if (cancel) j * w[hit[2L]] else colSums(M[hit, ] * w[hit])
                out
            }
            sums <- reference(rep(1, n))
            scores <- reference(u)
            step <- bind(M, by = g)
            for (nt in c(1L, 4L)) {
                options(xtx.threads = nt)
                got <- design_statistic(M, "sum", by = g)
                expect_identical(got, sums)
                expect_true(strict_identical(got, design_statistic(M, "sum", by = g)))
                expect_identical(design_statistic(M, "mean", by = g), sums / counts)
                expect_identical(crossprod(g, M), sums)
                expect_identical(crossprod(g * u, M), scores)
                expect_identical(design_statistic(M, "sum", by = g, weights = u), scores)

                full <- step(y = u)
                expect_identical(full$keys, keys)
                expect_identical(unname(full$score), unname(scores))
                expect_identical(as.vector(full$total), vapply(keys, function(k) sum(u[key == k]), 0))
                expect_true(strict_identical(step(y = u), full))
                for (name in c("score", "total")) {
                    expect_true(strict_identical(step(y = u, outputs = name), full[c("keys", name)]))
                }
                expect_identical(unname(step(y = rep(1, n), outputs = "score")$score), unname(sums))

                ## Exceptional values affect only their own group and column.
                bad <- M
                bad[which(key == 40L)[1L], 1:2] <- c(NA_real_, NaN)
                bad[which(key == 10L)[1:2], 1L] <- c(Inf, -Inf)
                bad[which(key == 10L)[3L], 2L] <- Inf
                want <- sums
                want["40", 1:2] <- c(NA_real_, NaN)
                want["10", 1:2] <- c(NaN, Inf)
                expect_identical(design_statistic(bad, "sum", by = g), want)
                expect_identical(crossprod(g, bad), want)
                expect_error(step(y = replace(u, hit[2L], Inf), outputs = "score"), "non-finite|domain|range")
            }
        }
    }
})

local({
    ## The first product rounds to a power of two. Its residual is within
    ## the two roundings of a term, in complete column batches and the tail.
    d <- 2^-27
    scales <- 2^((-9):9)
    X <- outer(c(1 + d, -1, -1, 1 + d), scales)
    g <- design_groups(X, data.frame(key = c(0L, 1L, 0L, 1L)))
    w <- c(1 - d, 1, 1, 1 - d)
    want <- outer(c(1, 1), -d * d * scales)
    got <- unname(design_statistic(X, "sum", by = g, weights = w))
    expect_true(within_contract(got, want, outer(c(2, 2), scales), 2, n = nrow(X)))
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    key <- integer(16385L)
    key[1:8] <- c(1L, 1L, 1L, 2L, 2L, 3L, 4L, 4L)
    x <- numeric(length(key))
    x[1:8] <- c(2^60, 1, -2^60, 7, -7, 1e-165, 1e-165, 1e-165)
    w <- rep(1, length(x))
    w[7:8] <- 2^-527
    X <- design_matrix(matrix(x, length(x), 17L))
    g <- design_groups(X, data.frame(key))
    ## The last two products round to zero separately, before the sum.
    tiny <- .Machine$double.xmin * .Machine$double.eps
    want <- matrix(c(0, 1, 0, 1e-165, tiny), 5L, 17L)
    rounded <- want
    rounded[5L, ] <- 0
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        got <- unname(design_statistic(X, "sum", by = g, weights = w))
        expect_identical(got[-5L, ], want[-5L, ])
        expect_true(within_contract(got[5L, ], want[5L, ], tiny, 2, under = tiny))
        expect_identical(unname(crossprod(g, w * X)), rounded)
    }
})

local({
    old <- options(xtx.threads = 1L)
    chunk <- XtX:::xtx_min_chunk_rows(1L)
    on.exit({
        XtX:::xtx_min_chunk_rows(chunk)
        options(old)
    })

    ## A singleton partition is a permutation, including when group order
    ## differs from row order. Exercise a partial byte of group membership.
    i <- seq_len(2051L)
    M <- outer(i, 1:5, function(i, j) (i + 3 * j) %% 23 - 11)
    M[1L, 1:2] <- c(0.5, 1.5)
    X <- design_matrix(M)
    w <- (i %% 7L - 3) / 2
    tiny <- .Machine$double.xmin * .Machine$double.eps
    for (key in list(i, c(i[i %% 2L == 0L], i[i %% 2L == 1L]))) {
        g <- design_groups(M, data.frame(key), levels = data.frame(key = i))
        step <- design_prepare(function(X, y) list(score = crossprod(X, y)),
                               M, coefficients = NULL, rows = "y", by = g)
        rows <- order(key)
        for (nt in c(1L, 4L)) {
            options(xtx.threads = nt)
            expect_identical(unname(step(y = w)$score), (M * w)[rows, ])
            expect_identical(unname(crossprod(g, M)), M[rows, ])
            expect_identical(unname(crossprod(g, w * X)), (M * w)[rows, ])
        }
        small <- replace(w, 1L, tiny)
        expect_identical(unname(step(y = small)$score), (M * small)[rows, ])
        expect_error(step(y = replace(w, 1L, Inf)), "non-finite|domain|range")
        expect_error(step(y = replace(w, 1L, .Machine$double.xmax)), "non-finite|domain|range")
    }

    ## G == n also permits a duplicate and an empty group. The product of the
    ## entry and the weight is rounded before the sum.
    d <- 2^-27
    A <- matrix(c(1 + d, 2, -1), 3L, 1L)
    u <- c(1 - d, 2, 1)
    g <- design_groups(A, data.frame(key = c(1L, 2L, 1L)), levels = data.frame(key = 1:3))
    got <- unname(design_statistic(A, "sum", by = g, weights = u))
    expect_true(within_contract(got, matrix(c(-d * d, 4, 0)), c(2, 4, 0), 2))
    expect_identical(got[2:3, ], c(4, 0))
    expect_identical(unname(crossprod(g, u * design_matrix(A))), matrix(c(0, 4, 0)))
})
