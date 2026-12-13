## Gram blocks without the full Gram (xtx#3d4a), cross-Grams of two designs
## on the same rows, and Gram matrices per group in one pass (xtx#qxxc),
## against dense references.
source("helpers.R")
library(XtX)

op_matprod <- options(matprod = "internal")  # (0 * Inf gives NaN in the references)
sel <- XtX:::xtx_gram_sel
near <- function(a, b, tol = 1e-10) expect_equal(unname(a), unname(b), tolerance = tol)
same_na <- function(a, b) {
    a <- unname(a); b <- unname(b)
    expect_identical(is.na(a), is.na(b))
    expect_identical(is.infinite(a) & !is.na(a), is.infinite(b) & !is.na(b))
    ok <- is.finite(b)
    expect_equal(a[ok], b[ok], tolerance = 1e-10)
}

set.seed(42)
n <- 400
d <- data.frame(y = rnorm(n), x = rnorm(n), z = runif(n, 0.5, 2),
                f = factor(sample(letters[1:6], n, TRUE), levels = letters[1:7]),  # "g" unused
                h = factor(sample(c("p", "q", "r"), n, TRUE)), k = sample(1:9, n, TRUE),
                g = sample(c("u", "v", "w", "s"), n, TRUE, prob = c(0.7, 0.2, 0.08, 0.02)))
D <- design_matrix(y ~ x * f + log(z) + h, d)
X <- as.matrix(D)
p <- ncol(X)
w <- runif(n, -1, 2)
I <- c(3, 1, 3, p, 8)  # request order, a repeat
J <- c(2, p, 5, 5, 1)

## ---------------------------------------------------------------------------
## A. Blocks of one design
## ---------------------------------------------------------------------------

near(crossprod(D[, I]), crossprod(X[, I]))
near(crossprod(D[, I], D[, J]), crossprod(X[, I], X[, J]))
near(crossprod(D[, I], w * D[, J]), crossprod(X[, I], w * X[, J]))
near(crossprod(w * D[, I], D[, J]), crossprod(X[, I], w * X[, J]))
near(crossprod(D[, I], D), crossprod(X[, I], X))
near(crossprod(D, D[, J]), crossprod(X, X[, J]))
expect_identical(dimnames(crossprod(D[, I], D[, J])), list(colnames(X)[I], colnames(X)[J]))
## by name, and the kernel itself (the dispatch picks the full product for
## this narrow design)
near(crossprod(D[, c("x", "fb", "x")]), crossprod(X[, c("x", "fb", "x")]))
near(sel(D, NULL, I, I), crossprod(X[, I]))
near(sel(D, NULL, I, J), crossprod(X[, I], X[, J]))
near(sel(D, NULL, NULL, J), crossprod(X, X[, J]))
near(sel(w * D, NULL, I, I), crossprod(X[, I], w^2 * X[, I]))
near(sel(D, w * D, I, J), crossprod(X[, I], w * X[, J]))
## no columns
expect_identical(dim(crossprod(D[, integer(0)])), c(0L, 0L))
expect_identical(dim(sel(D, NULL, integer(0), J)), c(0L, length(J)))
## combinations, scaled rows, row subsets, dense designs
d1 <- transform(d, x = x + 1)
Jc <- design_matrix(D, d1) - design_matrix(D, d)
Xc <- as.matrix(design_matrix(D, d1)) - X
near(crossprod(Jc[, I], Jc[, J]), crossprod(Xc[, I], Xc[, J]))
near(crossprod((2 * Jc)[, I], w * Jc[, J]), crossprod(2 * Xc[, I], w * Xc[, J]))
near(crossprod(D[1:50, ][, I]), crossprod(X[1:50, I]))
Dd <- design_matrix(unname(X) + 0)
near(crossprod(Dd[, I], Dd[, J]), crossprod(X[, I], X[, J]))
near(sel(Dd, NULL, I, J), crossprod(X[, I], X[, J]))
## all the columns on one side (D[, j] of all of them in order is D itself)
near(crossprod(Dd[, I], Dd), crossprod(X[, I], X))
near(crossprod(Dd[, I], w * Dd[, seq_len(p)]), crossprod(X[, I], w * X))
near(crossprod(Dd, Dd[, J]), crossprod(X, X[, J]))

## a wide design (implicit treatment contrasts): the block is computed from
## its columns, without the p x p product, and equals the dense columns
local({
    set.seed(7)
    m <- 3000
    L <- 2500
    dw <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(L, m, TRUE), levels = 1:L),
                     h = factor(sample(5, m, TRUE)))
    W <- design_matrix(y ~ x + h + f, dw)
    expect_true(XtX:::xtx_sel_pays(W, NULL, 8, 8))
    expect_false(XtX:::xtx_sel_pays(W, NULL, ncol(W), ncol(W)))
    K <- c(1, 2, 3, ncol(W), 100, 2, 1500)
    XK <- as.matrix(W[, K])
    near(crossprod(W[, K]), crossprod(XK))
    near(crossprod(W[, K], W[, c(7, 2)]), crossprod(XK, as.matrix(W[, c(7, 2)])))
    ww <- runif(m)
    near(crossprod(W[, K], ww * W[, K]), crossprod(XK, ww * XK))
})

## non-finite entries: a column left out never counts; one selected gives
## the dense block's NaN (0 * Inf) and Inf
local({
    dn <- d
    dn$x[c(4, 9)] <- c(Inf, -Inf)
    dn$z[11] <- Inf
    Dn <- design_matrix(y ~ x * f + log(z) + h, dn)
    Xn <- as.matrix(Dn)
    for (a in list(c(1, 3), c(2, 3, 2), c(p, 1), seq_len(p), which(colnames(Xn) == "log(z)")))
        for (b in list(c(1, 4), p, c(2, 2))) {
            same_na(crossprod(Dn[, a]), crossprod(Xn[, a, drop = FALSE]))
            same_na(crossprod(Dn[, a], Dn[, b]), crossprod(Xn[, a, drop = FALSE], Xn[, b, drop = FALSE]))
            same_na(sel(Dn, NULL, a, a), crossprod(Xn[, a, drop = FALSE]))
            same_na(sel(Dn, NULL, a, b), crossprod(Xn[, a, drop = FALSE], Xn[, b, drop = FALSE]))
        }
    expect_true(all(is.finite(crossprod(Dn[, c(1, 5)]))))  # (x left out)
    wn <- w
    wn[3] <- NaN
    same_na(sel(wn * Dn, NULL, c(1, 3), c(1, 3)), crossprod(Xn[, c(1, 3)], wn^2 * Xn[, c(1, 3)]))
    same_na(sel(Dn, wn * Dn, c(1, 5), c(1, 4)), crossprod(Xn[, c(1, 5)], wn * Xn[, c(1, 4)]))
})

## threads: the same values
local({
    m <- 40000
    dt <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(300, m, TRUE)))
    Dt <- design_matrix(y ~ x + f, dt)
    K <- c(1, 2, 50, 2)
    op <- options(xtx.threads = 1L)
    a <- sel(Dt, NULL, K, K)
    options(xtx.threads = 4L)
    near(sel(Dt, NULL, K, K), a, 1e-12)
    options(op)
})

## ---------------------------------------------------------------------------
## B. Cross-Grams of two designs on the same rows
## ---------------------------------------------------------------------------

Z <- design_matrix(~ poly(x, 2) + h:z + k, d)
Zm <- as.matrix(Z)
near(crossprod(D, Z), crossprod(X, Zm))
near(crossprod(D, w * Z), crossprod(X, w * Zm))
near(crossprod(w * D, Z), crossprod(X, w * Zm))
near(crossprod(D[, I], Z), crossprod(X[, I], Zm))
near(crossprod(D[, I], Z[, c(3, 1, 3)]), crossprod(X[, I], Zm[, c(3, 1, 3)]))
near(crossprod(Jc, Z), crossprod(Xc, Zm))
near(sel(D, Z, I, c(2, 2)), crossprod(X[, I], Zm[, c(2, 2)]))
expect_identical(dimnames(crossprod(D, Z)), list(colnames(X), colnames(Zm)))
expect_error(crossprod(D, design_matrix(~ x, d[1:10, ])), "same number of rows")

## remote designs: clear errors
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(y ~ x + h, con, table = "d")
    R2 <- design_matrix(y ~ z, con, table = "d")
    expect_error(crossprod(R, R2), "same design")
    ## blocks of one remote design: its Gram matrix at the columns
    Xr <- as.matrix(R)
    expect_equal(unname(crossprod(R[, c(3, 1, 3)], R[, 2])), unname(crossprod(Xr[, c(3, 1, 3)], Xr[, 2, drop = FALSE])))
    test_con_done(con)
}

options(op_matprod)
