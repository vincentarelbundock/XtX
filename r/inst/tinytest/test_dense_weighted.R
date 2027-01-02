if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
source("helpers.R")

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, b, w) {
        eta <- as.vector(X %*% b)
        list(total = sum(eta), gram = crossprod(X, X * w))
    }
    compare <- function(M, weights) {
        X <- design_matrix(M)
        step <- XtX::design_prepare(products, X, rows = "w")
        b <- seq_len(ncol(M)) / ncol(M)
        for (w in weights) {
            ref <- products(M, b, w)
            z <- step(b = b, w = w)
            expect_equal(z$total, ref$total, tolerance = 1e-11)
            grams <- list(crossprod(X, X * w), crossprod(X, weights = w), z$gram)
            for (G in grams) {
                expect_identical(G, t(G))
                expect_equal(unname(G), unname(ref$gram), tolerance = 1e-11)
            }
        }
        grams
    }

    ## Several row panels with an incomplete final panel.
    set.seed(907)
    n <- 32771L
    M <- matrix(rnorm(n * 9L), n, dimnames = list(NULL, letters[1:9]))
    positive <- runif(n, 0.1, 2)
    signed <- positive * rep_len(c(1, -1, 0), n)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        compare(M, list(positive, numeric(n), signed))

        ## The two terms of the off-diagonal are exactly 2^53 and
        ## 1 - 2^53. Scaling both columns by sqrt(2) loses this residual.
        A <- cbind(c(1, 1), c(2^52, 1 - 2^53))
        for (G in compare(A, list(c(2, 1)))) expect_identical(G[1, 2], 1)
    }

    ## Opposite rows cancel exactly, leaving only the middle row, up to
    ## the error of a sum with these terms.
    ## Exercise a finite, overflowing and underflowing absolute square
    ## sum, plus a column that is zero on the weight support.
    M <- rbind(c(1, 2^100, 0, 0), c(2, 3, 2^-300, 0),
               c(1, 2^100, 0, 0), c(0, 0, 0, 1))
    X <- design_matrix(M)
    gram <- function(X, w) list(G = crossprod(X, X * w))
    step <- design_prepare(gram, X, coefficients = NULL, rows = "w")
    for (w in list(c(2^60, 1, -2^60, 0),
                   c(2^900, 2^-474, -2^900, 0),
                   c(0, -2^-474, 0, 0))) {
        expected <- w[2] * outer(M[2, ], M[2, ])
        for (G in list(crossprod(X, X * w), step(w = w)$G)) {
            expect_true(within_contract(unname(G), expected, crossprod(abs(M), abs(M * w))))
        }
    }

    ## Reconstruct the signed norms across a packed column boundary.
    ## Equal products on the first and last rows cancel exactly.
    d <- data.frame(x = rep_len(c(2, 3), 1025L), z = rep_len(c(-1, 4), 1025L))
    X <- design_matrix(~ x * z, d)
    w <- numeric(nrow(d))
    w[c(1L, 2L, nrow(d))] <- c(2^80, 1, -2^80)
    M <- unname(as.matrix(X))
    expect_true(within_contract(unname(crossprod(X, X * w)), outer(M[2, ], M[2, ]),
                                crossprod(abs(M), abs(M * w)), n = nrow(M)))

    ## Small representable weights must survive the range checks.
    B <- cbind(c(1, 3), c(-2, 4))
    tiny <- 2^-700
    for (G in compare(B, list(c(tiny, 0)))) {
        expect_equal(unname(G) / tiny, outer(B[1, ], B[1, ]))
    }
    X <- design_matrix(B)
    step <- XtX::design_prepare(products, X, rows = "w")
    bad <- c(NA_real_, 1)
    for (w in list(bad, c(NaN, 1), c(Inf, 1), c(-Inf, 1))) {
        ref <- crossprod(B, B * w)
        expect_identical(unname(crossprod(X, X * w)), ref)
        expect_identical(unname(crossprod(X, weights = w)), ref)
    }
    expect_error(step(b = c(0, 0), w = bad), "non-finite")
    expect_equal(step(b = c(0, 0), w = c(1, 1))$gram, crossprod(B))

    ## Equal dimensions do not make two designs the same operand.
    Y <- B[, 2:1]
    w <- c(1, -2)
    expect_equal(unname(crossprod(X, design_matrix(Y) * w)), crossprod(B, Y * w))
})

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    for (k in c(-1, 1)) {
        X <- design_matrix(matrix(2^c(-350 * k, 350 * k), 1L))
        w <- -2^(1000 * k)
        ## With k = -1, w times the small column is zero. The large column
        ## would have multiplied this loss of half the least subnormal.
        under <- if (k < 0) 2^(350 - 1075) else 0
        for (G in list(crossprod(X, X * w), crossprod(X, weights = w))) {
            expect_identical(G, t(G))
            expect_true(within_contract(G[1, 2], w, abs(w), n = 1, under = under))
        }
    }
    ## The scaled second column overflows, but the off-diagonal terms
    ## are exactly 2^1023, -2^1023, 2^1023 in row order.
    X <- design_matrix(cbind(c(2^-6, -2^23, 2^-6), rep(2^1000, 3L)))
    w <- c(2^29, 1, 2^29)
    for (G in list(crossprod(X, X * w), crossprod(X, weights = w))) {
        expect_identical(G[1, 1], 2^46 + 2^18)
        expect_identical(G[1, 2], 2^1023)
        expect_identical(G[2, 1], 2^1023)
        expect_identical(G[2, 2], Inf)
    }
    X <- design_matrix(rbind(c(3, 5), c(0, 0)))
    for (w in c(0.1, 0.1 * 2^-600)) {
        G <- crossprod(X, X * w)
        expect_identical(G, t(G))
        expect_identical(G[1, 2], 3 * (5 * w))
    }
})

local({
    old <- options(xtx.threads = 4L)
    on.exit(options(old))
    ## Isolate the last value so a skipped tiny contribution is visible.
    M <- matrix(1, 65539L, 3L)
    M[, 3L] <- 0
    run <- function(M, w = 1) {
        .Call(XtX:::C_xtx_graph_tiles, list(M), list(w), c(2L, 0L, -1L),
              c(0L, 0L, 0L, 0L), 4L, NULL, 1L)
    }
    for (x in c(NaN, Inf, 1e300)) {
        M[nrow(M), 3L] <- x
        expect_null(run(M))
        expect_null(run(M, rep(1, nrow(M))))
    }
    for (x in c(1e-300, 1)) {
        M[nrow(M), 3L] <- x
        n <- as.double(nrow(M))
        expect_identical(run(M)[[1L]], matrix(c(n, n, x, n, n, x, x, x, x * x), 3L))
    }
})

local({
    old <- options(xtx.threads = 4L)
    chunk <- XtX:::xtx_min_chunk_rows(1L)
    on.exit({
        XtX:::xtx_min_chunk_rows(chunk)
        options(old)
    })
    ## Identical endpoint rows have opposite weights. The only surviving
    ## contribution lies near a worker boundary. It is below the
    ## second-order error, also of a level. The sum of the weights is exact.
    classes <- matrix(520, 4L, 4L)
    classes[2L, ] <- classes[, 2L] <- c(0, 0, 2, 2)
    n <- 32771L
    d <- data.frame(x = rep(1, n), z = rep(2, n),
                    f = factor(rep_len(c("b", "a"), n)))
    X <- design_matrix(~ f + x + z, d)
    M <- as.matrix(X)
    gram <- function(X, b, w) {
        v <- w * plogis(drop(X %*% b))
        list(H = crossprod(X, X * v), total = sum(v))
    }
    step <- design_prepare(gram, X, rows = "w")
    b <- c(0.125, 0.375, -0.25, 0.5)
    w <- numeric(n)
    w[c(1L, n)] <- c(2^100, -2^100)
    for (i in c(8192L, 8193L, 16385L, 16386L, 24578L, 24579L)) {
        w[i] <- 1
        out <- step(b = b, w = w)
        expect_equal(out$total, plogis(sum(M[i, ] * b)), tolerance = 1e-14)
        expected <- out$total * outer(M[i, ], M[i, ])
        v <- w * plogis(drop(M %*% b))
        mass <- unname(crossprod(abs(M), abs(M * v)))
        expect_true(within_contract(unname(out$H), unname(expected), mass, c = classes, n = n))
        expect_identical(out$H, step(b = b, w = w, outputs = "H")$H)
        w[i] <- 0
    }

    ## A binary treatment factor has one column, with a structural zero
    ## on the second row. Preserve the least subnormal in the other row.
    w[1:2] <- c(2^-1074, 1)
    w[n] <- 0
    direct <- function(X, w) list(H = crossprod(X, X * w))
    H <- design_prepare(direct, X, coefficients = NULL, rows = "w")(w = w)$H
    expect_identical(H[2, 3], 2^-1074)
    expect_identical(H[2, 4], 2^-1073)
    expect_identical(unname(crossprod(X, X * w)), unname(H))
})
