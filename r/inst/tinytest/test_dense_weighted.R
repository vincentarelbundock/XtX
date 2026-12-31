if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L)
    on.exit(options(old))
    products <- function(X, b, w) {
        eta <- as.vector(X %*% b)
        list(total = sum(eta), gram = crossprod(X, X * w))
    }
    compare <- function(M, weights) {
        X <- design_matrix(M)
        step <- XtX:::xtx_prepare_rows(products, X, rows = "w")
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

    ## Small representable weights must survive the range checks.
    B <- cbind(c(1, 3), c(-2, 4))
    tiny <- 2^-700
    for (G in compare(B, list(c(tiny, 0)))) {
        expect_equal(unname(G) / tiny, outer(B[1, ], B[1, ]))
    }
    X <- design_matrix(B)
    step <- XtX:::xtx_prepare_rows(products, X, rows = "w")
    bad <- c(NA_real_, 1)
    expect_true(all(is.na(crossprod(X, X * bad))))
    expect_true(all(is.na(crossprod(X, weights = bad))))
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
        for (G in list(crossprod(X, X * w), crossprod(X, weights = w))) {
            expect_identical(G[1, 2], w)
            expect_identical(G[2, 1], w)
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
    ## A constant weight with no active projection still needs a safe
    ## design on every worker, including the final partial panel.
    M <- matrix(1, 65539L, 3L)
    run <- function(prepared) {
        .Call(XtX:::C_xtx_graph_tiles, M, NULL, matrix(c(2L, 1L, 0L), 1L),
              list(1), c(1L, 0L, 0L), nrow(M), 4L, prepared)
    }
    for (prepared in c(FALSE, TRUE)) {
        for (x in c(NaN, 1e-300, 1e300)) {
            M[nrow(M), 3L] <- x
            expect_null(run(prepared))
        }
        M[nrow(M), 3L] <- 1
        expect_equal(run(prepared)$info, matrix(nrow(M), 3L, 3L))
    }
})
