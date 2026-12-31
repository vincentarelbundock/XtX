## Gram blocks without the full Gram (xtx#3d4a), cross-Grams of two designs
## on the same rows, and Gram matrices per group in one pass (xtx#qxxc),
## against dense references.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

op_matprod <- options(matprod = "internal") # (0 * Inf gives NaN in the references)
sel <- XtX:::xtx_gram_sel
near <- function(a, b, tol = 1e-10) expect_equal(unname(a), unname(b), tolerance = tol)
same_na <- function(a, b) {
    a <- unname(a)
    b <- unname(b)
    expect_identical(is.na(a), is.na(b))
    expect_identical(is.infinite(a) & !is.na(a), is.infinite(b) & !is.na(b))
    ok <- is.finite(b)
    expect_equal(a[ok], b[ok], tolerance = 1e-10)
}

set.seed(42)
n <- 400
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n, 0.5, 2),
    f = factor(sample(letters[1:6], n, TRUE), levels = letters[1:7]), # "g" unused
    h = factor(sample(c("p", "q", "r"), n, TRUE)),
    k = sample(1:9, n, TRUE),
    g = sample(c("u", "v", "w", "s"), n, TRUE, prob = c(0.7, 0.2, 0.08, 0.02))
)
D <- design_matrix(y ~ x * f + log(z) + h, d)
X <- as.matrix(D)
p <- ncol(X)
w <- runif(n, -1, 2)
I <- c(3, 1, 3, p, 8) # request order, a repeat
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
## by name, and the kernel itself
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

## A narrow request stays direct even below 64 columns or with many rows.
local({
    for (p in c(63L, 128L)) {
        x <- design_matrix(~ ., as.data.frame(matrix(rnorm(4096L * (p - 1L)), 4096L)))
        expect_true(XtX:::xtx_sel_pays(x, NULL, 2L, 2L))
        near(crossprod(x[, c(1L, p)]), crossprod(as.matrix(x)[, c(1L, p)]))
    }
})

## a wide design (implicit treatment contrasts): the block is computed from
## its columns, without the p x p product, and equals the dense columns
local({
    set.seed(7)
    m <- 600
    L <- 500
    dw <- data.frame(
        y = rnorm(m),
        x = rnorm(m),
        f = factor(sample(L, m, TRUE), levels = 1:L),
        h = factor(sample(5, m, TRUE))
    )
    W <- design_matrix(y ~ x + h + f, dw)
    expect_true(XtX:::xtx_sel_pays(W, NULL, 8, 8))
    expect_false(XtX:::xtx_sel_pays(W, NULL, ncol(W), ncol(W)))
    K <- c(1, 2, 3, ncol(W), 100, 2, 400)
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
    for (a in list(c(1, 3), c(2, 3, 2), c(p, 1), seq_len(p), which(colnames(Xn) == "log(z)"))) {
        for (b in list(c(1, 4), p, c(2, 2))) {
            same_na(crossprod(Dn[, a]), crossprod(Xn[, a, drop = FALSE]))
            same_na(crossprod(Dn[, a], Dn[, b]), crossprod(Xn[, a, drop = FALSE], Xn[, b, drop = FALSE]))
            same_na(sel(Dn, NULL, a, a), crossprod(Xn[, a, drop = FALSE]))
            same_na(sel(Dn, NULL, a, b), crossprod(Xn[, a, drop = FALSE], Xn[, b, drop = FALSE]))
        }
    }
    expect_true(all(is.finite(crossprod(Dn[, c(1, 5)])))) # (x left out)
    wn <- w
    wn[3] <- NaN
    same_na(sel(wn * Dn, NULL, c(1, 3), c(1, 3)), crossprod(Xn[, c(1, 3)], wn^2 * Xn[, c(1, 3)]))
    same_na(sel(Dn, wn * Dn, c(1, 5), c(1, 4)), crossprod(Xn[, c(1, 5)], wn * Xn[, c(1, 4)]))
})

## threads: the same values (scheduling scale lowered to 64 rows, 8192 by default;
## the structured kernels' blocks of 2048 rows: 4 blocks)
local({
    m <- 6500
    dt <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(300, m, TRUE)))
    Dt <- design_matrix(y ~ x + f, dt)
    K <- c(1, 2, 50, 2)
    op <- options(xtx.threads = 1L)
    old_chunk <- XtX:::xtx_min_chunk_rows(64)
    on.exit(XtX:::xtx_min_chunk_rows(old_chunk))
    a <- sel(Dt, NULL, K, K)
    b <- crossprod(Dt, by = dt$f)
    options(xtx.threads = 4L)
    near(sel(Dt, NULL, K, K), a, 1e-12)
    near(crossprod(Dt, by = dt$f), b, 1e-12)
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
expect_error(crossprod(D, design_matrix(~x, d[1:10, ])), "same number of rows")

## ---------------------------------------------------------------------------
## C. Gram matrices per group
## ---------------------------------------------------------------------------

blocks <- function(A, B, g, wt = rep(1, nrow(A)), lv = sort(unique(g))) {
    out <- array(0, c(ncol(A), ncol(B), length(lv)))
    for (k in seq_along(lv)) {
        r <- g == lv[k]
        out[,, k] <- crossprod(A[r, , drop = FALSE], wt[r] * B[r, , drop = FALSE])
    }
    out
}
gr <- design_groups(D, d["g"])
G <- crossprod(D, by = gr)
expect_identical(dim(G), c(p, p, 4L))
expect_identical(dimnames(G), list(colnames(X), colnames(X), c("s", "u", "v", "w")))
near(G, blocks(X, X, d$g))
## the sum over the groups is the Gram matrix
near(apply(G, 1:2, sum), crossprod(X))
## weights: on y, or carried by the grouping
Gw <- crossprod(D, w * D, by = gr)
near(Gw, blocks(X, X, d$g, w))
near(crossprod(D, by = w * gr), Gw)
near(apply(Gw, 1:2, sum), crossprod(X, w * X))
## a vector of groups, columns, two designs
near(crossprod(D, by = d$k), blocks(X, X, d$k))
expect_identical(dimnames(crossprod(D, by = d$k))[[3]], as.character(1:9))
near(crossprod(D[, I], Z, by = d$g), blocks(X[, I], Zm, d$g))
near(crossprod(Jc[, I], w * Jc[, J], by = gr), blocks(Xc[, I], Xc[, J], d$g, w))
near(crossprod(Dd, by = gr), blocks(X, X, d$g))
## the global column space: a group without a level has zeros there
G1 <- crossprod(D, by = gr)[,, "s"]
miss <- setdiff(levels(d$f)[-1], unique(as.character(d$f[d$g == "s"])))
for (lv in miss) {
    expect_true(all(G1[paste0("f", lv), ] == 0))
}
expect_true(all(G[, "fg", ] == 0)) # (the unused level)
## leave one group out by subtraction: the Gram matrix of the other rows
for (k in seq_len(gr$G)) {
    lab <- gr$levels$g[k]
    near(crossprod(X, w * X) - Gw[,, k], crossprod(X[d$g != lab, ], w[d$g != lab] * X[d$g != lab, ]), 1e-9)
}
## one group; one group per row; skewed and unsorted groups
near(crossprod(D, by = rep(1, n))[,, 1], crossprod(X))
G_row <- crossprod(D[, c(1, 2)], by = seq_len(n))
expect_identical(dim(G_row), c(2L, 2L, as.integer(n)))
near(G_row[,, 17], tcrossprod(X[17, c(1, 2)]))
gs <- ifelse(seq_len(n) %% 97 == 0, n - seq_len(n), 0L)
near(crossprod(D, by = gs), blocks(X, X, gs))
## batches: the groups asked for, in that order; their sum is the whole
near(crossprod(D, by = gr, groups = c(3, 1)), G[,, c(3, 1)])
expect_identical(dimnames(crossprod(D, by = gr, groups = 2))[[3]], "u")
tot <- crossprod(D, by = gr, groups = 1:2)[,, 1] +
    crossprod(D, by = gr, groups = 1:2)[,, 2] +
    apply(crossprod(D, by = gr, groups = 3:4), 1:2, sum)
near(tot, crossprod(X))
## the output-size guard, and errors
expect_error(crossprod(D, by = gr, max_size = 100), "4 x 17 x 17")
expect_error(crossprod(D, by = gr, max_size = 100), "groups =")
expect_identical(dim(crossprod(D, by = gr, groups = 1, max_size = 300)), c(p, p, 1L))
expect_error(crossprod(D, by = gr, groups = 5), "")
expect_error(crossprod(D, by = gr, groups = c(1, 1)), "twice")
expect_error(crossprod(D, by = d$g[-1]), "one value per row")
expect_error(crossprod(D, by = replace(d$g, 3, NA)), "missing values")
expect_error(crossprod(D, groups = 1), "go with `by`")
expect_error(crossprod(D, D, by = gr, w = w), "not `w`")
near(crossprod(D, D, by = gr, weights = w), Gw) # (xtx#7t62, test_crossprod_weights.R)
expect_error(crossprod(D, by = design_groups(D[1:10, ], d["g"][1:10, , drop = FALSE])), "groups 10 rows")
expect_error(crossprod(D, matrix(1, n, 2), by = gr), "designs in memory")
## names in any order
near(crossprod(by = gr, x = D), G)

## few large groups: the structured product of each group's rows (the
## same values as the pass of the row kernels)
local({
    set.seed(11)
    m <- 9000
    dl <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(5, m, TRUE)), g = sample(3, m, TRUE))
    Dl <- design_matrix(y ~ x * f, dl)
    Xl <- as.matrix(Dl)
    wl <- runif(m)
    expect_false(is.null(XtX:::xtx_gram_groups_loop(Dl, NULL, NULL, NULL, dl$g, 3L)))
    near(crossprod(Dl, by = dl$g), blocks(Xl, Xl, dl$g))
    near(crossprod(Dl, wl * Dl, by = dl$g), blocks(Xl, Xl, dl$g, wl))
    near(crossprod(Dl[, c(4, 2, 4)], wl * Dl[, c(1, 3)], by = dl$g), blocks(Xl[, c(4, 2, 4)], Xl[, c(1, 3)], dl$g, wl))
    near(crossprod(Dl[, c(4, 2)], Dl, by = dl$g, groups = c(3, 1)), blocks(Xl[, c(4, 2)], Xl, dl$g, lv = c(3, 1)))
    near(crossprod(Dl, by = dl$g), XtX:::xtx_gram_sel(Dl, NULL, codes = dl$g, G = 3L))
})

## Empty middle group, dropped rows, stable order at the batch threshold.
local({
    codes <- rep(c(3L, 1L, 0L), 3072)
    plan <- .Call(XtX:::C_xtx_gram_partition, 2L, 2L, 2L, codes, 3L, NULL)
    expect_identical(plan[[1L]], c(seq.int(2L, 9216L, 3L), seq.int(1L, 9216L, 3L)))
    expect_identical(plan[[2L]], c(0L, 3072L, 3072L, 6144L))
    codes[1L] <- 0L
    expect_true(is.null(.Call(XtX:::C_xtx_gram_partition, 2L, 2L, 2L, codes, 3L, NULL)))
})

## A narrow block of a wide parent and a batch with few selected rows.
local({
    codes <- rep(1L, 2048)
    D <- design_matrix(~ 0 + f, data.frame(f = factor(rep(1:512, 4))))
    expect_true(is.null(XtX:::xtx_gram_groups_loop(D, NULL, 1L, 1L, codes, 1L)))
    near(crossprod(D[, 1], by = codes, max_size = 1), array(4, c(1, 1, 1)))
    codes[-1] <- 0L
    expect_true(is.null(XtX:::xtx_gram_groups_loop(D, NULL, NULL, NULL, codes, 1L)))
})

## remote designs: clear errors
if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(y ~ x + h, con, table = "d")
    R2 <- design_matrix(y ~ z, con, table = "d")
    rg <- design_groups(R, "g")
    expect_error(crossprod(R, by = rg), "not available for remote designs")
    expect_error(crossprod(R[, 1:2], by = rg), "not available for remote designs")
    expect_error(crossprod(R, R2), "same design")
    ## blocks of one remote design: its Gram matrix at the columns
    Xr <- as.matrix(R)
    expect_equal(unname(crossprod(R[, c(3, 1, 3)], R[, 2])), unname(crossprod(Xr[, c(3, 1, 3)], Xr[, 2, drop = FALSE])))
    test_con_done(con)
}

options(op_matprod)

## Plan a very wide temporary and a large output without allocating either.
expect_identical(.Call(XtX:::C_xtx_repair_rows, 0L), 262144L)
expect_identical(.Call(XtX:::C_xtx_repair_rows, 3L), 87381L)
expect_identical(.Call(XtX:::C_xtx_repair_rows, 2^21), 1L)
expect_identical(.Call(XtX:::C_xtx_group_values, 2^20, 2^20, 2^20), 2^60)
expect_identical(XtX:::the$group_max, 1e8)

local({
    set.seed(137)
    D <- design_matrix(~., as.data.frame(matrix(rnorm(131 * 80), 131)))
    X <- as.matrix(D)
    w <- rnorm(131)
    g <- seq_len(131) %% 3
    for (cols in list(c(81, 1, 3), c(3, 1, 3))) {
        B <- D[, cols]
        Z <- X[, cols]
        V <- matrix(rnorm(9), 3)
        near(quadratic_diagonal(B, V), rowSums((Z %*% V) * Z))
        near(crossprod(B), crossprod(Z))
        near(crossprod(B, weights = w), crossprod(Z, Z * w))
        ref <- lapply(c(2, 0), function(i) crossprod(Z[g == i, ], Z[g == i, ] * w[g == i]))
        near(crossprod(B, by = g, weights = w, groups = c(3L, 1L)), simplify2array(ref))
    }
})

## Numeric interactions and a short last block on either side of the dot-product cutoff.
d <- data.frame(x = rnorm(4099), z = rnorm(4099))
for (k in c(4L, 5L)) {
    d$m <- I(matrix(rnorm(k * nrow(d)), ncol = k))
    D <- design_matrix(~ x * z + m, d)
    expect_equal(crossprod(D), crossprod(as.matrix(D)), tolerance = 1e-10)
}
d$x[4099] <- Inf
d$z[4099] <- 0
D <- design_matrix(~ x * z, d)
same_na(crossprod(D), crossprod(as.matrix(D)))
