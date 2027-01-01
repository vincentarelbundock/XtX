if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

local({
    old <- options(xtx.threads = 1L, xtx.structured = TRUE)
    on.exit(options(old))

    ## Each observation occurs three times so the two large weights
    ## cancel on exactly the same design entries, including the reference.
    i <- rep(0:383, each = 3L)
    n <- length(i)
    f <- factor(i %% 8L, levels = 0:7, labels = letters[1:8])
    g <- factor((i %/% 8L) %% 8L, levels = 0:7, labels = levels(f))
    x <- as.double(i %% 11L - 5L)
    w <- seq_len(n) %% 13 - 6
    cancel <- rep(c(2^60, 1, -2^60), length.out = n)
    middle <- rep(c(0, 1, 0), length.out = n)

    ## Use the same labels for both encodings even when their memberships
    ## differ. The dense columns come directly from the row codes.
    make <- function(full, reduced, x) {
        labels <- levels(full)
        slopes <- paste0("x:", labels)
        X <- design_blocks(list(
            list(names = "(Intercept)"),
            list(names = "x", values = list(x)),
            list(names = labels, codes = full),
            list(names = labels[-1L], codes = reduced, positions = 2:8),
            list(names = slopes, codes = full, values = list(x)),
            list(names = slopes[-1L], codes = reduced, positions = 2:8, values = list(x))
        ), n = n)
        F <- diag(8)[as.integer(full), ]
        R <- diag(8)[as.integer(reduced), -1L]
        M <- cbind(1, x, F, R, x * F, x * R)
        colnames(M) <- c("(Intercept)", "x", labels, labels[-1L], slopes, slopes[-1L])
        list(X = X, M = M)
    }
    products <- function(X, Z, w) {
        list(plain = crossprod(X), gram = crossprod(X, X * w), mixed = crossprod(X, Z * w))
    }
    bind <- design_compile(products, designs = c("X", "Z"), coefficients = NULL, rows = "w")
    check <- function(pair, order = NULL, weights = w, effective = weights) {
        X <- pair$X
        M <- pair$M
        ## A second view of the same inputs includes two copies of one level.
        j <- c(1:2, 11:17, 26:32, 4L, 4L)
        Z <- cbind(X[, j])
        N <- M[, j]
        if (!is.null(order)) {
            X <- cbind(X[, order])
            M <- M[, order]
        }
        expect_identical(as.matrix(X), M)
        expect_identical(as.matrix(Z), N)
        ## All reference products and sums are exactly representable integers.
        ref <- products(M, N, effective)
        expect_identical(products(X, Z, weights), ref)
        step <- bind(list(X = X, Z = Z))
        got <- step(w = weights)
        expect_identical(got, lapply(ref, unname))
        expect_identical(step(w = weights, outputs = "gram"), got["gram"])
        expect_identical(step(w = weights, outputs = "mixed"), got["mixed"])
        step
    }

    shared <- make(f, f, x)
    separate <- make(f, g, x)
    changed <- make(g, g, 2 - x)
    for (threads in c(1L, 4L)) {
        options(xtx.threads = threads)
        first <- check(shared)
        before <- first(w = w)
        ## Rebind the same program to new rows, unrelated memberships,
        ## reversed term order and different permutations of the same codes.
        check(changed)
        check(separate)
        check(shared, c(1:2, 11:17, 3:10, 26:32, 18:25))
        check(shared, c(1:2, 10:3, 12:17, 11L, 18:25, 32:26))
        check(shared, weights = cancel, effective = middle)
        expect_identical(first(w = w), before)
    }
})
