## crossprod(x, y, weights = w) of designs (xtx#7t62): t(X) diag(w) Y, as
## Python's D.crossprod(other, weights=, by=, groups=, max_size=). The
## values of the dense product; the bits of the route crossprod(x, w * y)
## wherever one design is on both sides or two designs differ; the
## symmetric kernel for a combination of two designs; identical rows grouped
## or not; remote designs, statement for statement; and what is refused.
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
    list(crossprod(D, weights = w), crossprod(D, w * D), crossprod(X, w * X)),
    list(crossprod(D, D, weights = w), crossprod(D, w * D), crossprod(X, w * X)),
    list(crossprod(s * D, weights = w), crossprod(s * D, w * (s * D)), crossprod(s * X, w * s * X)),
    ## An explicit weight multiplies completed entries. With a scale on
    ## each side of an unweighted product, both entries round first.
    list(crossprod(s * D, D, weights = w), crossprod(s * D, D, weights = w, by = rep(1L, n))[,,1L], crossprod(s * X, w * X)),
    list(crossprod(D, Z, weights = w), crossprod(D, w * Z), crossprod(X, w * Zm)),
    list(crossprod(D[, I], weights = w), crossprod(D[, I], w * D[, I]), crossprod(X[, I], w * X[, I])),
    list(crossprod(D[, I], D[, J], weights = w), crossprod(D[, I], w * D[, J]), crossprod(X[, I], w * X[, J])),
    list(crossprod(D[, I], D, weights = w), crossprod(D[, I], w * D), crossprod(X[, I], w * X)),
    list(crossprod(D, Z[, c(2, 1)], weights = w), crossprod(D, w * Z[, c(2, 1)]), crossprod(X, w * Zm[, c(2, 1)])),
    list(crossprod(D50, weights = w[1:50]), crossprod(D50, w[1:50] * D50), crossprod(X[1:50, ], w[1:50] * X[1:50, ])),
    list(crossprod(Dd, weights = w), crossprod(Dd, w * Dd), crossprod(X, w * X)),
    list(crossprod(Dd[, I], Dd[, J], weights = w), crossprod(Dd[, I], w * Dd[, J]), crossprod(X[, I], w * X[, J]))
)
for (k in seq_along(cases)) {
    if (k == 4L) {
        ## One group has the sums of a grouped product, not its blocks.
        expect_true(all(abs(cases[[k]][[1L]] - cases[[k]][[2L]]) <= 1e-12 * abs(cases[[k]][[1L]])), info = paste("case", k))
    } else expect_identical(cases[[k]][[1L]], cases[[k]][[2L]], info = paste("case", k))
    near(cases[[k]][[1L]], cases[[k]][[3L]])
}
near(crossprod(s * D, D, weights = w), crossprod(s * D, w * D))
expect_identical(dimnames(crossprod(D[, I], Z, weights = w)), list(colnames(X)[I], colnames(Zm)))
## (the route sees one design only when both sides are one object: two
## subsets D[i, ] written out are two designs for it, never for `weights`)
near(crossprod(D[1:50, ], weights = w[1:50]), crossprod(D[1:50, ], w[1:50] * D[1:50, ]), 1e-12)
## no weights, and weights of one, are the plain product
expect_identical(crossprod(D, weights = NULL), crossprod(D))
near(crossprod(D, weights = rep(1, n)), crossprod(X))

## a wide design: the block comes from its columns, without the p x p product
local({
    set.seed(8)
    m <- 600
    dw <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(500, m, TRUE), levels = 1:500))
    W <- design_matrix(y ~ x + f, dw)
    K <- c(1, 2, 100, 2, ncol(W))
    ww <- runif(m)
    XK <- as.matrix(W[, K])
    expect_identical(crossprod(W[, K], weights = ww), crossprod(W[, K], ww * W[, K]))
    near(crossprod(W[, K], weights = ww), crossprod(XK, ww * XK))
})

## per group, in batches, with the output-size guard; the weights of a
## grouping multiply
Gw <- crossprod(D, weights = w, by = gr)
expect_identical(Gw, crossprod(D, w * D, by = gr))
near(Gw, blocks(X, X, d$g, w))
near(apply(Gw, 1:2, sum), crossprod(X, w * X))
expect_identical(
    crossprod(D[, I], Z, weights = w, by = d$g, groups = c(3, 1)),
    crossprod(D[, I], w * Z, by = d$g, groups = c(3, 1))
)
near(crossprod(D[, I], Z, weights = w, by = d$g, groups = c(3, 1)), blocks(X[, I], Zm, d$g, w, c("w", "u")))
expect_identical(crossprod(D, weights = w, by = s * gr), crossprod(D, (s * w) * D, by = gr))
expect_error(crossprod(D, weights = w, by = gr, max_size = 100), "max_size")
## Full and selected products on large groups.
local({
    set.seed(11)
    m <- 3L * 2048L
    dl <- data.frame(y = rnorm(m), x = rnorm(m), f = factor(sample(4, m, TRUE)), g = sample(3, m, TRUE))
    Dl <- design_matrix(y ~ x * f, dl)
    Xl <- as.matrix(Dl)
    wl <- runif(m)
    expect_identical(crossprod(Dl, weights = wl, by = dl$g), crossprod(Dl, wl * Dl, by = dl$g))
    near(crossprod(Dl, weights = wl, by = dl$g), blocks(Xl, Xl, dl$g, wl))
    a <- c(3L, 2L, 3L)
    b <- c(1L, 4L)
    near(crossprod(Dl[, a], Dl[, b], weights = wl, by = dl$g), blocks(Xl[, a], Xl[, b], dl$g, wl))
})

## Overflowing terms can cancel to a finite residual. Missing weights
## in other groups retain their own NA or NaN payloads.
local({
    old <- options(xtx.threads = 1L, matprod = "default")
    on.exit(options(old))
    D <- design_matrix(~ 0 + x + y + z, data.frame(
        x = c(2, 1, 2, 1, 1), y = c(4, 3, 4, 1, 1), z = c(1, 1, 1, 1, 0)))
    huge <- .Machine$double.xmax
    w <- c(huge, 1, -huge, NaN, NA_real_)
    g <- c(1L, 1L, 1L, 2L, 3L)
    a <- c(2L, 1L, 2L)
    b <- c(1L, 3L)
    for (M in list(D, design_matrix(as.matrix(D)))) {
        out <- crossprod(M[, a], M[, b], weights = w, by = g, groups = c(3L, 1L, 2L))
        expect_identical(as.vector(out[, , 1L]), rep(NA_real_, 6L))
        expect_identical(as.vector(out[, , 2L]), rep(c(3, 1, 3), 2L))
        expect_true(all(is.nan(out[, , 3L])))
        expect_identical(crossprod(M[, a], M[, b], weights = w, by = g, groups = 1L),
                         out[, , 2L, drop = FALSE])
        expect_identical(crossprod(M[, a], w * M[, b], by = g, groups = 1L),
                         out[, , 2L, drop = FALSE])
    }
})

## ---------------------------------------------------------------------------
## B. A combination of two designs with itself: the symmetric product with
## the weights (the route takes the two-design kernel: equal up to rounding)
## ---------------------------------------------------------------------------

D1 <- design_matrix(D, transform(d, x = x + 1))
Jc <- (0.5 + abs(s)) * D1 - D
Xc <- (0.5 + abs(s)) * as.matrix(D1) - X
G <- crossprod(Jc, weights = w)
near(G, crossprod(Xc, w * Xc))
near(G, crossprod(Jc, w * Jc), 1e-12)
expect_true(isSymmetric(G))
expect_identical(crossprod(Jc, Jc, weights = w), G)
## Distributing the explicit weight over the two terms would overflow.
half <- design_matrix(~ 0 + x, data.frame(x = .5))
expect_identical(as.vector(crossprod(2 * half - half, weights = .Machine$double.xmax)),
                 .Machine$double.xmax / 4)
near(crossprod(Jc[, I], Jc[, J], weights = w), crossprod(Xc[, I], w * Xc[, J]))
near(crossprod(Jc[, I], weights = w), crossprod(Xc[, I], w * Xc[, I]))
near(crossprod(Jc, weights = w, by = gr), blocks(Xc, Xc, d$g, w))
near(crossprod(Jc[, I], Jc, weights = w, by = gr, groups = 2), blocks(Xc[, I], Xc, d$g, w, "v"))
## with another design, the route
expect_identical(crossprod(Jc, Z, weights = w), crossprod(Jc, w * Z))
near(crossprod(Jc, Z, weights = w), crossprod(Xc, w * Zm))

## ---------------------------------------------------------------------------
## C. Repeated rows keep their own weights under every compression setting.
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
            Dn <- design_matrix(D, dr)
            Jn <- design_matrix(D, transform(dr, x = x + 1)) - 0.5 * Dn
            info <- sprintf("dedup %s, structured %s", format(mode), structured)
            expect_equal(
                unname(crossprod(Dn, weights = wr)),
                unname(crossprod(Xr, wr * Xr)),
                tolerance = 1e-10,
                info = info
            )
            expect_identical(crossprod(Dn, weights = wr), crossprod(Dn, wr * Dn), info = info)
            expect_equal(
                unname(crossprod(Jn, weights = wr)),
                unname(crossprod(Xj, wr * Xj)),
                tolerance = 1e-10,
                info = info
            )
            expect_equal(
                unname(crossprod(Dn[, I], Dn[, J], weights = wr, by = gk)),
                blocks(Xr[, I], Xr[, J], gk, wr),
                tolerance = 1e-10,
                info = info
            )
            expect_equal(
                unname(crossprod(Jn, weights = wr, by = gk)),
                blocks(Xj, Xj, gk, wr),
                tolerance = 1e-10,
                info = info
            )
            options(op)
        }
    }
})

## ---------------------------------------------------------------------------
## D. The weights: one value per row, of any value
## ---------------------------------------------------------------------------

expect_identical(crossprod(D, weights = d$x > 0), crossprod(D, as.numeric(d$x > 0) * D)) # logical
expect_identical(crossprod(D, weights = d$id), crossprod(D, d$id * D)) # integer
expect_identical(crossprod(D, weights = matrix(w, ncol = 1L)), crossprod(D, w * D)) # one column
near(crossprod(D, weights = numeric(n)), matrix(0, p, p))
## missing and infinite weights: where the dense product has them
wn <- w
wn[c(3, 9, 20)] <- c(NA, Inf, NaN)
for (obj in list(list(D, X), list(Jc, Xc), list(Dd, X))) {
    Gn <- crossprod(obj[[1L]], weights = wn)
    ref <- crossprod(obj[[2L]], wn * obj[[2L]])
    expect_true(same_numbers(Gn, ref))
    expect_identical(Gn, crossprod(obj[[1L]], wn * obj[[1L]]))
}
## Check the missing payload of both explicit operands, too.
expect_identical(unname(is.nan(crossprod(Jc, Jc, weights = wn))),
                 unname(is.nan(crossprod(Xc, wn * Xc))))
expect_error(crossprod(D, weights = w[-1]), "one value per row of `x`: 300, not 299")
expect_error(crossprod(D, weights = 2), "one value per row of `x`: 300, not 1")
expect_error(crossprod(D, weights = cbind(w, w)), "must be a numeric vector")
expect_error(crossprod(D, weights = factor(d$g)), "must be a numeric vector")
expect_error(crossprod(D, weights = list(w)), "must be a numeric vector")
expect_error(crossprod(D, weights = d["w"]), "must be a numeric vector")
expect_error(crossprod(D, weights = "w"), "In memory, `weights` is a numeric vector")
expect_error(crossprod(D, weights = w, by = gr[["codes"]][-1]), "one value per row")
expect_error(crossprod(D, weights = w[-1], by = gr), "one value per row of `x`: 300, not 299")
expect_error(crossprod(D, design_matrix(~x, d[1:10, ]), weights = w), "same number of rows")

## ---------------------------------------------------------------------------
## E. The arguments are read from the call: by name, in any order, also
## through `...`
## ---------------------------------------------------------------------------

expect_identical(crossprod(weights = w, x = D), crossprod(D, w * D))
expect_identical(crossprod(D, weights = w, y = Z), crossprod(D, w * Z))
expect_identical(crossprod(D, by = gr, weights = w), Gw)
expect_identical(lapply(list(D, Z), crossprod, weights = w), list(crossprod(D, w * D), crossprod(Z, w * Z)))
fwd <- function(...) crossprod(...)
fwd_y <- function(x, ...) crossprod(x, ...)
expect_identical(fwd_y(D, weights = w), crossprod(D, w * D))
expect_error(fwd_y(D, w = w), "not `w`")
expect_identical(fwd(D, weights = w), crossprod(D, w * D))
expect_identical(fwd(D, Z, weights = w, by = d$g), crossprod(D, w * Z, by = d$g))
expect_identical(fwd(D, d$y), crossprod(D, d$y))
expect_identical(do.call(crossprod, list(D, weights = w)), crossprod(D, w * D))
## weights go by name: a third argument was once ignored
expect_error(crossprod(D, D, w), "at most two unnamed arguments")
expect_error(fwd(D, D, w), "at most two unnamed arguments")
expect_error(crossprod(D, weights = w, weights = w), "given twice")
expect_error(crossprod(D, w = w), "`weights`, `by`, `groups` and `max_size`, not `w`")

## ---------------------------------------------------------------------------
## F. Refused: the products that are not a Gram matrix of designs (Python's
## D.T @ y and g.T @ D take no weights)
## ---------------------------------------------------------------------------

expect_error(crossprod(D, d$y, weights = w), "goes with the Gram matrix of designs")
expect_error(crossprod(D, cbind(d$y, 1), weights = w), "goes with the Gram matrix of designs")
expect_error(crossprod(D[, I], d$y, weights = w), "goes with the Gram matrix of designs")
expect_error(crossprod(gr, D, weights = w), "a grouping carries its own weights")
near(crossprod(w * D, d$y), crossprod(X, w * d$y)) # (the spelling the message gives)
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
    as_route(crossprod(R, weights = "w"), crossprod(R, "w" * R), crossprod(X, w * X))
    as_route(crossprod(R, R, weights = "w"), crossprod(R, "w" * R), crossprod(X, w * X))
    as_route(crossprod(R, weights = DBI::SQL("z * w")), crossprod(R, DBI::SQL("z * w") * R), crossprod(X, d$z * w * X))
    as_route(crossprod(R, weights = zw), crossprod(R, zw * R), crossprod(X, d$z * w * X))
    ## scaled rows: X' diag(s^2 w) X, and with another scale of the same design
    as_route(crossprod("s" * R, weights = "w"), crossprod("s" * R, "w" * ("s" * R)), crossprod(X, s^2 * w * X))
    as_route(crossprod("s" * R, R, weights = "w"), crossprod("s" * R, "w" * R), crossprod(X, s * w * X))
    ## columns, selected rows
    as_route(crossprod(R[, I], R[, J], weights = "w"), crossprod(R[, I], "w" * R[, J]), crossprod(X[, I], w * X[, J]))
    Rf <- R[DBI::SQL("z > 1"), ]
    keep <- d$z > 1
    as_route(crossprod(Rf, weights = "w"), crossprod(Rf, "w" * Rf), crossprod(X[keep, ], w[keep] * X[keep, ]))
    as_route(crossprod(weights = "w", x = R), crossprod(R, "w" * R), crossprod(X, w * X))
    ## the weights: a column name, SQL or a column of the design, not values
    expect_error(crossprod(R, weights = w), "must be a column name")
    expect_error(crossprod(R, weights = 2), "must be a column name")
    expect_error(crossprod(R, weights = "nope"), "`weights`: no column `nope`")
    expect_error(crossprod(R, weights = "g"), "not numeric")
    expect_error(crossprod(R, weights = c("w", "z")), "weights")
    expect_error(crossprod(R, weights = DBI::SQL("w +")), "`weights`: invalid SQL expression")
    expect_error(crossprod(R, weights = with(R2, w)), "another remote design")
    expect_error(crossprod(R, weights = cbind(zw, zw)), "`weights` must be one column")
    expect_error(crossprod(D, weights = zw), "In memory, `weights` is a numeric vector")
    ## refused as without weights, or as in memory
    expect_error(crossprod(R, weights = "w", by = "g"), "not available for remote designs")
    expect_error(crossprod(R, R2, weights = "w"), "same design")
    expect_error(crossprod(R, D, weights = "w"), "two designs in memory, or one remote design")
    expect_error(crossprod(R, "y", weights = "w"), "goes with the Gram matrix of designs")
    expect_error(crossprod(R, "y", "w"), "at most two unnamed arguments")
    near(crossprod("w" * R, "y"), crossprod(X, w * d$y), 1e-8) # (the spelling the message gives)
    ## a missing weight: missing products, as a missing scale
    DBI::dbExecute(con, "UPDATE d SET w = NULL WHERE id = 1")
    expect_true(all(is.na(crossprod(R, weights = "w"))))
    test_con_done(con)
}

## weights near 1e200: exactly symmetric, and right where w * x * z is in range
## though w * x or w * z is not
d <- data.frame(x = c(1e200, 0, 0, 1), z = c(1e-200, 1, 2, 3), f = factor(c("a", "b", "a", "b")))
w <- c(1e200, 1, 1, 1)
for (fo in list(~ x + z, ~ z + x, ~ z + f, ~ x * f + z)) {
    D <- design_matrix(fo, d)
    for (G in list(crossprod(D, weights = w), crossprod(D, D, weights = w), crossprod(D, w * D))) {
        expect_identical(G, t(G))
        if (all(c("x", "z") %in% colnames(D))) expect_equal(G["x", "z"], 1e200, tolerance = 1e-15)
        expect_equal(G["z", "z"], 14, tolerance = 1e-15)
    }
}
Z <- design_matrix(~ 0 + z, d)
X <- design_matrix(~ 0 + x, d)
expect_equal(crossprod(X, Z, weights = w)[1, 1], 1e200, tolerance = 1e-15)
expect_equal(crossprod(Z, X, weights = w)[1, 1], 1e200, tolerance = 1e-15)
## missing and infinite weights: those of the dense product
for (bad in c(NA, NaN, Inf, -Inf)) {
    e <- data.frame(x = c(1, 0, 2), z = c(0, 3, 4))
    D <- design_matrix(~ x + z, e)
    v <- c(1, bad, 1e200)
    M <- model.matrix(~ x + z, e)
    expect_equal(crossprod(D, weights = v), crossprod(M, v * M))
}
set.seed(8)
d <- data.frame(x = rnorm(300), f = factor(rep(1:3, 100)))
w <- 10^runif(300, 190, 200)
D <- design_matrix(~ x * f, d)
expect_identical(crossprod(D, weights = w), t(crossprod(D, weights = w)))
expect_equal(crossprod(D, weights = w), crossprod(as.matrix(D), w * as.matrix(D)))

options(op_matprod)

## A plain matrix loses dispatch and base crossprod treats weights as y.
local({
    a <- cbind(u = 1:5, v = (1:5)^2)
    D <- design_matrix(a)
    y <- 5:1
    w <- c(-1, 0, 2, 3, 4)
    B <- cbind(a, y)
    bound <- cbind(D, y)
    expect_equal(crossprod(bound, weights = w), crossprod(B, w * B))
    expect_equal(lapply(list(bound), crossprod, weights = w)[[1]], crossprod(B, w * B))
    expect_error(tcrossprod(D, weights = c(1, 2)), "only")
    expect_error(tcrossprod(D, diag(2), ignored = TRUE), "ignored")
})
