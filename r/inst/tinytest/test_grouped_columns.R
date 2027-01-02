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
    ## The first product rounds to a power of two. Its residual must
    ## survive across complete column batches and the short tail.
    d <- 2^-27
    scales <- 2^((-9):9)
    X <- outer(c(1 + d, -1, -1, 1 + d), scales)
    g <- design_groups(X, data.frame(key = c(0L, 1L, 0L, 1L)))
    w <- c(1 - d, 1, 1, 1 - d)
    want <- outer(c(1, 1), -d * d * scales)
    expect_identical(unname(design_statistic(X, "sum", by = g, weights = w)), want)
})
