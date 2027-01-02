if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))
    d <- data.frame(y = seq_len(5L), row.names = letters[1:5])
    z <- matrix(as.double(1:15), 5, dimnames = list(NULL, c("foo", "bar", "baz")))
    attr(z, "source") <- "payload only"
    d$Z <- z
    check <- function(D, M) {
        expect_identical(as.matrix(D), M)
        plain <- M
        attr(plain, "assign") <- attr(plain, "contrasts") <- NULL
        a <- setNames(seq_len(ncol(M)) / 2, rev(colnames(M)))
        for (op in c("-", "+", "*", "/")) {
            expect_identical(design_sweep(D, a, op), sweep(plain, 2L, unname(a), op))
        }
        expect_identical(as.matrix(D), M)
    }

    D <- design_matrix(y ~ 0 + Z, d)
    M <- model.matrix(y ~ 0 + Z, d)
    check(D, M)
    idx <- c(2, 2, 4, 1)
    check(D[idx, ], model.matrix(y ~ 0 + Z, d[idx, ]))
    check(D[1, ], model.matrix(y ~ 0 + Z, d[1, , drop = FALSE]))
    expect_identical(d$Z, z)

    ## The formula supplies column names and assignments. The input
    ## matrix's custom attributes stay with its owner.
    d$Z <- z[, 1, drop = FALSE]
    check(design_matrix(~ 0 + Z, d), model.matrix(~ 0 + Z, d))
    d$Z <- I(z)
    check(design_matrix(~ 0 + Z, d), model.matrix(~ 0 + Z, d))
    d$Z <- z
    before <- design_sweep(D, colMeans(D))
    options(xtx.structured = FALSE)
    expect_identical(design_sweep(D, colMeans(D)), before)
})

local({
    old <- options(xtx.structured = TRUE)
    on.exit(options(old))
    i <- seq_len(32771L)
    d <- data.frame(id = i)
    d$Z <- cbind(a = as.double(i %% 3L), b = 0, c = i / 7)
    d$Z[c(1L, 3L, 8192L, 30000L), 1L] <- c(-0, NaN, NA_real_, Inf)
    X <- design_matrix(~ 0 + Z, d, na.action = na.pass)
    M <- as.matrix(X)
    attr(M, "assign") <- NULL
    target <- methods::as(M, "CsparseMatrix")
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        S <- methods::as(X, "CsparseMatrix")
        expect_identical(S@p, target@p)
        expect_identical(S@i, target@i)
        expect_identical(S@x, target@x)
        expect_identical(dimnames(S), dimnames(M))
        for (op in c("-", "+", "*", "/")) {
            v <- c(2, 0, NA_real_)
            expect_identical(design_sweep(X, v, op), sweep(M, 2L, v, op))
        }
        expect_identical(as.matrix(S), M)
    }
})
