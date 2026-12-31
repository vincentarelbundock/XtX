## Row-scaled Gram matrices should agree with dense values in either
## multiplication order and yield the same SQL on remote designs.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

op_matprod <- options(matprod = "internal") # (0 * Inf gives NaN in the references)
near <- function(a, b, tol = 1e-10) expect_equal(unname(a), unname(b), tolerance = tol)
blocks <- function(A, B, g, wt, lv = sort(unique(g))) {
    out <- array(0, c(ncol(A), ncol(B), length(lv)))
    for (k in seq_along(lv)) {
        r <- g == lv[k]
        out[,, k] <- crossprod(A[r, , drop = FALSE], wt[r] * B[r, , drop = FALSE])
    }
    out
}

set.seed(7)
n <- 300
d <- data.frame(
    y = rnorm(n),
    x = round(rnorm(n), 1),
    z = runif(n, 0.5, 2),
    f = factor(sample(letters[1:5], n, TRUE)),
    h = factor(sample(c("p", "q", "r"), n, TRUE)),
    g = sample(c("u", "v", "w"), n, TRUE),
    id = seq_len(n)
)
d$w <- runif(n, -1, 2) # (signed)
d$s <- round(rnorm(n), 2)
fo <- y ~ x * f + log(z) + h
D <- design_matrix(fo, d)
Z <- design_matrix(~ poly(x, 2) + h:z, d)
X <- as.matrix(D)
Zm <- as.matrix(Z)
p <- ncol(X)
w <- d$w
s <- d$s
I <- c(3, 1, 3, p) # request order, a repeat
J <- c(2, p, 5)
Dd <- design_matrix(unname(X) + 0) # (backed by a dense matrix)
gr <- design_groups(D, d["g"])
D50 <- D[1:50, ]

## ---------------------------------------------------------------------------
## A. One design on both sides, or two different designs: the dense values,
## and the computation of crossprod(x, w * y), bit for bit
## ---------------------------------------------------------------------------

cases <- list(
    list(crossprod(D, D * w), crossprod(D, w * D), crossprod(X, w * X)),
    list(crossprod(s * D, (s * D) * w), crossprod(s * D, w * (s * D)), crossprod(s * X, w * s * X)),
    list(crossprod(s * D, D * w), crossprod(s * D, w * D), crossprod(s * X, w * X)),
    list(crossprod(D, Z * w), crossprod(D, w * Z), crossprod(X, w * Zm)),
    list(crossprod(D[, I], D[, I] * w), crossprod(D[, I], w * D[, I]), crossprod(X[, I], w * X[, I])),
    list(crossprod(D[, I], D[, J] * w), crossprod(D[, I], w * D[, J]), crossprod(X[, I], w * X[, J])),
    list(crossprod(D[, I], D * w), crossprod(D[, I], w * D), crossprod(X[, I], w * X)),
    list(crossprod(D, Z[, c(2, 1)] * w), crossprod(D, w * Z[, c(2, 1)]), crossprod(X, w * Zm[, c(2, 1)])),
    list(crossprod(D50, D50 * w[1:50]), crossprod(D50, w[1:50] * D50), crossprod(X[1:50, ], w[1:50] * X[1:50, ])),
    list(crossprod(Dd, Dd * w), crossprod(Dd, w * Dd), crossprod(X, w * X)),
    list(crossprod(Dd[, I], Dd[, J] * w), crossprod(Dd[, I], w * Dd[, J]), crossprod(X[, I], w * X[, J]))
)
for (k in seq_along(cases)) {
    expect_identical(cases[[k]][[1L]], cases[[k]][[2L]], info = paste("case", k))
    near(cases[[k]][[1L]], cases[[k]][[3L]])
}
expect_identical(dimnames(crossprod(D[, I], Z * w)), list(colnames(X)[I], colnames(Zm)))
near(crossprod(D[1:50, ], D[1:50, ] * w[1:50]), crossprod(D[1:50, ], w[1:50] * D[1:50, ]), 1e-12)
## no weights, and weights of one, are the plain product
expect_identical(crossprod(D, y = NULL), crossprod(D))
near(crossprod(D, D * rep(1, n)), crossprod(X))

## a wide design: the block comes from its columns, without the p x p product
local({
    set.seed(8)
    m <- 600
    dw <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(500, m, TRUE), levels = 1:500))
    W <- design_matrix(y ~ x + f, dw)
    K <- c(1, 2, 100, 2, ncol(W))
    ww <- runif(m)
    expect_true(XtX:::xtx_sel_pays(W, W * ww, length(K), length(K)))
    XK <- as.matrix(W[, K])
    expect_identical(crossprod(W[, K], W[, K] * ww), crossprod(W[, K], ww * W[, K]))
    near(crossprod(W[, K], W[, K] * ww), crossprod(XK, ww * XK))
})

## per group, in batches, with the output-size guard; the weights of a
## grouping multiply
Gw <- crossprod(D, D * w, by = gr)
expect_identical(Gw, crossprod(D, w * D, by = gr))
near(Gw, blocks(X, X, d$g, w))
near(apply(Gw, 1:2, sum), crossprod(X, w * X))
expect_identical(
    crossprod(D[, I], Z * w, by = d$g, groups = c(3, 1)),
    crossprod(D[, I], w * Z, by = d$g, groups = c(3, 1))
)
near(crossprod(D[, I], Z * w, by = d$g, groups = c(3, 1)), blocks(X[, I], Zm, d$g, w, c("w", "u")))
expect_identical(crossprod(D, D * w, by = s * gr), crossprod(D, (s * w) * D, by = gr))
expect_error(crossprod(D, D * w, by = gr, max_size = 100), "max_size")
## few large groups: the structured product of each group's rows
local({
    set.seed(11)
    m <- 3L * 2048L
    dl <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(4, m, TRUE)), g = sample(3, m, TRUE))
    Dl <- design_matrix(y ~ x * f, dl)
    Xl <- as.matrix(Dl)
    wl <- runif(m)
    expect_false(is.null(XtX:::xtx_gram_groups_loop(Dl, Dl * wl, NULL, NULL, dl$g, 3L)))
    expect_identical(crossprod(Dl, Dl * wl, by = dl$g), crossprod(Dl, wl * Dl, by = dl$g))
    near(crossprod(Dl, Dl * wl, by = dl$g), blocks(Xl, Xl, dl$g, wl))
})

## ---------------------------------------------------------------------------
## B. A combination of two designs with itself: the symmetric product with
## row scale as the weight of the symmetric kernel.
## ---------------------------------------------------------------------------

D1 <- design_matrix(D, transform(d, x = x + 1))
Jc <- (0.5 + abs(s)) * D1 - D
Xc <- (0.5 + abs(s)) * as.matrix(D1) - X
G <- crossprod(Jc, Jc * w)
near(G, crossprod(Xc, w * Xc))
near(G, crossprod(Jc, w * Jc), 1e-12)
expect_true(isSymmetric(G))
expect_identical(crossprod(Jc, w * Jc), G)
fold <- XtX:::xtx_gram_weights(Jc, Jc * w)
expect_true(is.null(fold$y) && identical(fold$w, w))
near(crossprod(Jc[, I], Jc[, J] * w), crossprod(Xc[, I], w * Xc[, J]))
near(crossprod(Jc[, I], Jc[, I] * w), crossprod(Xc[, I], w * Xc[, I]))
near(crossprod(Jc, Jc * w, by = gr), blocks(Xc, Xc, d$g, w))
near(crossprod(Jc[, I], Jc * w, by = gr, groups = 2), blocks(Xc[, I], Xc, d$g, w, "v"))
## with another design, the route
expect_identical(crossprod(Jc, Z * w), crossprod(Jc, w * Z))
near(crossprod(Jc, Z * w), crossprod(Xc, w * Zm))

## ---------------------------------------------------------------------------
## C. Identical rows, grouped or not (xtx.dedup): the weights of a pattern
## are summed, never those of its first row
## ---------------------------------------------------------------------------

local({
    set.seed(9)
    dr <- d[sample(25, 500, TRUE), ] # 25 patterns
    wr <- runif(500, -1, 2) # distinct within a pattern
    gk <- sample(2, 500, TRUE)
    Xr <- as.matrix(design_matrix(D, dr))
    Xj <- as.matrix(design_matrix(D, transform(dr, x = x + 1))) - 0.5 * Xr
    for (structured in c(TRUE, FALSE)) {
        for (mode in list(TRUE, FALSE, "auto")) {
            op <- options(xtx.dedup = mode, xtx.structured = structured)
            Dn <- design_matrix(D, dr) # (new objects: the groups are cached)
            Jn <- design_matrix(D, transform(dr, x = x + 1)) - 0.5 * Dn
            info <- sprintf("dedup %s, structured %s", format(mode), structured)
            expect_equal(
                unname(crossprod(Dn, Dn * wr)),
                unname(crossprod(Xr, wr * Xr)),
                tolerance = 1e-10,
                info = info
            )
            expect_identical(crossprod(Dn, Dn * wr), crossprod(Dn, wr * Dn), info = info)
            expect_equal(
                unname(crossprod(Jn, Jn * wr)),
                unname(crossprod(Xj, wr * Xj)),
                tolerance = 1e-10,
                info = info
            )
            expect_equal(
                unname(crossprod(Dn[, I], Dn[, J] * wr, by = gk)),
                blocks(Xr[, I], Xr[, J], gk, wr),
                tolerance = 1e-10,
                info = info
            )
            expect_equal(
                unname(crossprod(Jn, Jn * wr, by = gk)),
                blocks(Xj, Xj, gk, wr),
                tolerance = 1e-10,
                info = info
            )
            if (isTRUE(mode)) {
                expect_true(length(Jn$cache$groups$first) <= 25L, info = info)
                if (!structured) expect_true(length(Dn$cache$groups$first) <= 25L, info = info)
            }
            options(op)
        }
    }
})

## ---------------------------------------------------------------------------
## D. The weights: one value per row, of any value
## ---------------------------------------------------------------------------

expect_identical(crossprod(D, D * (d$x > 0)), crossprod(D, as.numeric(d$x > 0) * D)) # logical
expect_identical(crossprod(D, D * d$id), crossprod(D, d$id * D)) # integer
expect_identical(crossprod(D, D * matrix(w, ncol = 1L)), crossprod(D, w * D)) # one column
near(crossprod(D, D * numeric(n)), matrix(0, p, p))
## missing and infinite weights: where the dense product has them
wn <- w
wn[c(3, 9, 20)] <- c(NA, Inf, NaN)
for (obj in list(list(D, X), list(Jc, Xc), list(Dd, X))) {
    Gn <- crossprod(obj[[1L]], obj[[1L]] * wn)
    ref <- crossprod(obj[[2L]], wn * obj[[2L]])
    expect_identical(unname(is.na(Gn)), unname(is.na(ref)))
    expect_identical(Gn, crossprod(obj[[1L]], wn * obj[[1L]]))
}
## (outside the safe range of a scale, a combination takes the route)
expect_false(is.null(XtX:::xtx_gram_weights(Jc, Jc * wn)$y))
expect_error(crossprod(D, D * w[-1]), "one value per row")
expect_error(crossprod(D, D * w, by = gr[["codes"]][-1]), "one value per row")
expect_error(crossprod(D, D * w[-1], by = gr), "one value per row")
expect_error(crossprod(D, design_matrix(~x, d[1:10, ]) * w[1:10]), "same number of rows")

## Named arguments remain visible in forwarded calls. A removed argument
## must never silently become y, even if it is itself a valid response.
fwd <- function(...) crossprod(...)
expect_identical(crossprod(y = D * w, x = D), crossprod(D, w * D))
expect_identical(crossprod(x = D, y = Z * w), crossprod(D, w * Z))
expect_identical(crossprod(D, by = gr, y = D * w), Gw)
expect_identical(fwd(D, Z * w, by = d$g), crossprod(D, w * Z, by = d$g))
expect_identical(fwd(D, d$y), crossprod(D, d$y))
expect_error(crossprod(D, D, w), "at most two unnamed arguments")
expect_error(fwd(D, D, w), "at most two unnamed arguments")
expect_error(crossprod(D, w = w), "not `w`")
expect_error(crossprod(D, weights = w), "weights")
expect_error(fwd(D, weights = w), "weights")
expect_error(fwd(D, Z, weights = w, by = d$g), "weights")
expect_error(do.call(crossprod, list(D, weights = w)), "weights")
expect_error(crossprod(D[, I], weights = w), "weights")
expect_error(crossprod(gr, D, weights = w), "weights")
near(crossprod(w * D, d$y), crossprod(X, w * d$y))
## a sparse matrix first: an extra argument was once ignored
local({
    W <- Matrix::sparseMatrix(i = seq_len(n), j = match(d$g, c("u", "v", "w")), x = 1, dims = c(n, 3L))
    expect_error(crossprod(W, D, weights = w), "takes only `W` and `x`")
    expect_error(crossprod(W, D[, I], weights = w), "takes only `W` and `x`")
    near(crossprod(W, w * D), as.matrix(Matrix::crossprod(W, w * X)))
})

## ---------------------------------------------------------------------------
## G. Remote designs: the statements of crossprod(x, w * y)
## ---------------------------------------------------------------------------

if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(fo, con, table = "d")
    R2 <- design_matrix(fo, con, table = "d")
    ## the statements an expression sends, and its value
    queries <- function(expr) {
        op <- options(xtx.remote_debug = TRUE)
        on.exit(options(op))
        q <- character()
        v <- withCallingHandlers(expr, message = function(m) {
            q <<- c(q, conditionMessage(m))
            invokeRestart("muffleMessage")
        })
        list(value = v, sql = q)
    }
    as_route <- function(weighted, route, ref) {
        a <- queries(weighted)
        b <- queries(route)
        expect_true(length(a$sql) > 0L && identical(a$sql, b$sql))
        expect_identical(a$value, b$value)
        near(a$value, ref, 1e-8)
    }
    zw <- with(R, z * w)
    as_route(crossprod(R, R * "w"), crossprod(R, "w" * R), crossprod(X, w * X))
    as_route(crossprod(R, R * DBI::SQL("z * w")), crossprod(R, DBI::SQL("z * w") * R), crossprod(X, d$z * w * X))
    as_route(crossprod(R, R * zw), crossprod(R, zw * R), crossprod(X, d$z * w * X))
    ## scaled rows: X' diag(s^2 w) X, and with another scale of the same design
    as_route(crossprod("s" * R, ("s" * R) * "w"), crossprod("s" * R, "w" * ("s" * R)), crossprod(X, s^2 * w * X))
    as_route(crossprod("s" * R, R * "w"), crossprod("s" * R, "w" * R), crossprod(X, s * w * X))
    ## columns, selected rows
    as_route(crossprod(R[, I], R[, J] * "w"), crossprod(R[, I], "w" * R[, J]), crossprod(X[, I], w * X[, J]))
    Rf <- R[DBI::SQL("z > 1"), ]
    keep <- d$z > 1
    as_route(crossprod(Rf, Rf * "w"), crossprod(Rf, "w" * Rf), crossprod(X[keep, ], w[keep] * X[keep, ]))
    expect_error(crossprod(R, weights = "w"), "weights")
    expect_error(fwd(R, weights = "w"), "weights")
    expect_error(lapply(list(R), crossprod, weights = "w"), "weights")
    expect_error(do.call(crossprod, list(R, weights = "w")), "weights")
    expect_error(crossprod(R[, I], weights = "w"), "weights")
    expect_error(crossprod(R, R * "nope"), "no column `nope`")
    expect_error(crossprod(R, R * "g"), "not numeric")
    expect_error(crossprod(R, R * DBI::SQL("w +")), "invalid SQL expression")
    expect_error(crossprod(R, R * with(R2, w)), "another remote design")
    expect_error(crossprod(R, R * "w", by = "g"), "not available for remote designs")
    expect_error(crossprod(R, R2 * "w"), "same design")
    expect_error(crossprod(R, "y", "w"), "at most two unnamed arguments")
    near(crossprod("w" * R, "y"), crossprod(X, w * d$y), 1e-8) # (the spelling the message gives)
    ## a missing weight: missing products, as a missing scale
    DBI::dbExecute(con, "UPDATE d SET w = NULL WHERE id = 1")
    expect_true(all(is.na(crossprod(R, R * "w"))))
    test_con_done(con)
}

## weights near 1e200: exactly symmetric, and right where w * x * z is in range
## though w * x or w * z is not
d <- data.frame(x = c(1e200, 0, 0, 1), z = c(1e-200, 1, 2, 3), f = factor(c("a", "b", "a", "b")))
w <- c(1e200, 1, 1, 1)
for (fo in list(~ x + z, ~ z + x, ~ z + f, ~ x * f + z)) {
    D <- design_matrix(fo, d)
    for (G in list(crossprod(D, D * w), crossprod(y = D * w, x = D), crossprod(D, w * D))) {
        expect_identical(G, t(G))
        if (all(c("x", "z") %in% colnames(D))) expect_equal(G["x", "z"], 1e200, tolerance = 1e-15)
        expect_equal(G["z", "z"], 14, tolerance = 1e-15)
    }
}
Z <- design_matrix(~ 0 + z, d)
X <- design_matrix(~ 0 + x, d)
expect_equal(crossprod(X, Z * w)[1, 1], 1e200, tolerance = 1e-15)
expect_equal(crossprod(Z, X * w)[1, 1], 1e200, tolerance = 1e-15)
## missing and infinite weights: those of the dense product
for (bad in c(NA, NaN, Inf, -Inf)) {
    e <- data.frame(x = c(1, 0, 2), z = c(0, 3, 4))
    D <- design_matrix(~ x + z, e)
    v <- c(1, bad, 1e200)
    M <- model.matrix(~ x + z, e)
    expect_equal(crossprod(D, D * v), crossprod(M, v * M))
}
set.seed(8)
d <- data.frame(x = rnorm(300), f = factor(rep(1:3, 100)))
w <- 10^runif(300, 190, 200)
D <- design_matrix(~ x * f, d)
expect_identical(crossprod(D, D * w), t(crossprod(D, D * w)))
expect_equal(crossprod(D, D * w), crossprod(as.matrix(D), w * as.matrix(D)))

## Signed and zero weights with a dense design spanning several column panels.
local({
    set.seed(411)
    A <- matrix(rnorm(8193L * 131L), 8193L)
    X <- design_matrix(A)
    wt <- rep_len(c(1, -0.37, 0, 1.1), nrow(A))
    G <- crossprod(X, X * wt)
    expect_identical(G, t(G))
    near(G, crossprod(A, A * wt))
})

options(op_matprod)

## A bound design must retain dispatch to reject unused arguments.
local({
    a <- cbind(u = 1:5, v = (1:5)^2)
    D <- design_matrix(a)
    y <- 5:1
    w <- c(-1, 0, 2, 3, 4)
    B <- cbind(a, y)
    bound <- cbind(D, y)
    expect_equal(crossprod(bound, bound * w), crossprod(B, w * B))
    expect_error(lapply(list(bound), crossprod, weights = w), "weights")
    expect_error(tcrossprod(D, weights = c(1, 2)), "only")
    expect_error(tcrossprod(D, diag(2), ignored = TRUE), "ignored")
})

## A small remainder across row tiles, with and without signed weights.
local({
    A <- matrix(0, 40001, 2)
    A[c(1, 20001, 40001), ] <- cbind(c(1e10, 1, 1e10), c(1e10, 1, -1e10))
    D <- design_matrix(A)
    w <- rep(3, nrow(A))
    expect_equal(crossprod(D, D * w)[1, 2], 3)
    w[40001] <- -3
    expect_equal(diag(crossprod(D, D * w)), c(3, 3))
})

## Splitting the first weight into two square roots rounds the large term.
local({
    D <- design_matrix(cbind(c(1, 1), c(2^24, -2^25 + 2)))
    expect_identical(crossprod(D, D * c(2, 1))[1, 2], 2)
})
