if (!at_home()) exit_file("at home only: not run on CRAN")
## Each local scale applies to the preceding row, including a resolved difference.
library(XtX)
source("helpers.R")
old <- options(xtx.threads = 1L, matprod = "default")

## Compare shapes and exact values, ignoring labels and model attributes.
## identical() distinguishes NA_real_ from NaN.
same <- function(actual, expected) {
    expect_identical(dim(actual), dim(expected))
    expect_identical(as.double(actual), as.double(expected))
}

designs <- function(x) {
    data <- data.frame(x = x, z = x, f = factor(rep(letters[1:3], each = 2)))
    form <- ~ 0 + z + f:x
    ref <- model.matrix(form, data)
    list(ref = ref, inputs = list(design_matrix(matrix(as.double(ref), nrow(ref))), design_matrix(form, data)))
}

check_rows <- function(D, A) {
    same(as.matrix(D), A)
    b <- as.double(seq_len(ncol(A)))
    y <- as.double(seq_len(nrow(A)))
    same(D %*% b, A %*% b)
    same(crossprod(D, y), crossprod(A, y))
    expect_true(design_finite(D))
}

check_weighted <- function(D, A, w, key, pairs = FALSE) {
    compare <- function(actual, i) {
        rows <- A[i, , drop = FALSE]
        if (pairs) {
            ## Rows are 3v and v. The exact sum of their weighted outer
            ## products is (9 * (1 + eps) - (9 + 8 * eps)) vv' = eps vv',
            ## below the error of these products.
            v <- rows[seq.int(2L, nrow(rows), 2L), , drop = FALSE]
            want <- .Machine$double.eps * crossprod(v)
            return(expect_true(within_contract(unname(actual), unname(want), crossprod(abs(rows), abs(rows * w[i])))))
        }
        same(actual, crossprod(rows, rows * w[i]))
    }
    gram <- crossprod(D, weights = w)
    same(gram, crossprod(D, D * w))
    same(gram, t(gram))
    compare(gram, seq_len(nrow(A)))
    grouped <- crossprod(D, weights = w, by = key)
    same(grouped, crossprod(D, D * w, by = key))
    same(grouped, aperm(grouped, c(2, 1, 3)))
    for (k in sort(unique(key))) compare(grouped[, , k], which(key == k))
}

for (s in c(2^600, 2^-600)) {
    input <- designs(s * c(1, -2, 3, 1, 2, -1))
    A <- input$ref
    a <- c(1, -1, 2, 0.5, -2, 1) / s
    b <- rev(a)
    i <- c(5, 3, 1, 5, 2, 6)
    j <- c(4, 1, 4, 2)
    for (D in input$inputs) {
        ## Multiplying the scales first underflows or overflows. Each
        ## successive entry is representable, as is the final row.
        twice <- (D * (1 / s)) * (1 / s)
        ref <- (A * (1 / s)) * (1 / s)
        check_rows(twice, ref)
        check_rows(s * twice, s * ref)
        twice <- (a * D) * b
        ref <- (a * A) * b
        check_rows(twice, ref)
        Y <- s * twice[, j][i, ]
        B <- s * ref[i, j]
        check_rows(Y, B)
        check_weighted(Y, B, c(-3, 2, 4, -1, 2, -5), c(1, 2, 2, 1, 2, 1))
        ## Conversely, an actual overflow or underflow cannot be undone.
        same(as.matrix((D * s) * (1 / s)), (A * s) * (1 / s))
    }
}

## A signed weight sits outside the existing row scales.
big <- 2^600
eps <- .Machine$double.eps
input <- designs(rep(big, 6))
s <- big * rep(c(3, 1), 3)
w <- rep(c(1 + eps, -(9 + 8 * eps)), 3)
key <- rep(c(1, 2, 1), each = 2)
i <- c(5, 6, 1, 2, 5, 6, 3, 4)
j <- c(4, 1, 4, 2)
ref <- ((input$ref * (1 / big)) * (1 / big)) * s
for (D in input$inputs) {
    X <- ((D * (1 / big)) * (1 / big)) * s
    check_weighted(X, ref, w, key, pairs = TRUE)
    check_weighted(X[i, ][, j], ref[i, j], w[i], key[i], pairs = TRUE)
}

## Scaling either operand overflows. The difference is small enough.
left <- designs(big + 2^548 * c(1, 0, 1, 1, 0, 1))
right <- designs(rep(big, 6))
i <- c(5, 6, 3, 1, 3, 2)
s <- c(1, -1, 2, 3, 4, -2)
for (k in seq_along(left$inputs)) {
    X <- left$inputs[[k]]
    Y <- right$inputs[[k]]
    outer <- 2^424 * (X - Y)
    ref <- 2^424 * (left$ref - right$ref)
    check_rows(outer, ref)
    for (joint in list(outer[, j], 2^424 * (X[, j] - Y[, j]))) {
        final <- (joint * (3 * 2^-972)) * s
        result <- (ref[, j] * (3 * 2^-972)) * s
        check_rows(final[i, ], result[i, ])
        check_weighted(final[i, ], result[i, ], s[i], c(1, 2, 1, 1, 2, 2))
    }
}

## Nonfinite scales reach the implicit zeros of inactive levels.
input <- designs(rep(1, 6))
s <- c(Inf, -Inf, NaN, NA_real_, -1, 0)
ref <- (input$ref * 2) * s
for (D in input$inputs) {
    X <- (D * 2) * s
    same(as.matrix(X), ref)
    b <- rep(1, ncol(ref))
    same(X %*% b, ref %*% b)
    same(as.matrix(X[, j][c(2, 1, 4, 2), ]), ref[c(2, 1, 4, 2), j])
    expect_false(design_finite(X))
}
## An explicit weight multiplies already scaled entries, whether or not
## the two scales share a vector. Only the cross products can lose a weight
## times the small column: half the least subnormal per row, times the large
## column.
M <- cbind(x = c(2^600, 2^600), y = c(2^-600, 2^-600))
w <- rep(2^-600, 2L)
s <- rep(1, 2L)
for (D in list(design_matrix(M), design_matrix(~ 0 + x + y, as.data.frame(M)))) {
    X <- D * s
    for (Y in list(X, D * (s + 0))) {
        G <- crossprod(X, Y, weights = w)
        same(crossprod(X, Y * w), G)
        same(crossprod(X * w, Y), G)
        under <- 2 * 2^(600 - 1075)
        expect_true(within_contract(unname(G), matrix(c(2^601, 2^-599, 2^-599, 0), 2L),
                                    matrix(c(2^601, 2^-599, 2^-599, 0), 2L), under = matrix(c(0, under, under, 0), 2L)))
    }
}

## The two copies of 3 straddle 5 in the upper triangle. With weight
## 0.1, (w * 3) * 5 and (w * 5) * 3 differ by one ulp.
D <- design_matrix(cbind(x = c(3, 3), y = c(5, 5)))
A <- D[, c(1L, 2L, 1L)]
B <- D[, 2:1]
w <- c(0.1, -0.05)
G <- crossprod(A, A * w)
same(G, t(G))
same(G[1, ], G[3, ])
same(G[1, 2], 0.75)
rect <- crossprod(A, B * w)
## Another pair of designs can take the products in another order.
ulps <- function(actual, expected) expect_true(all(abs(actual - expected) <= 2 * .Machine$double.eps * abs(expected)))
ulps(rect, G[, 2:1])
ulps(rect, t(crossprod(B, A * w)))
ulps(rect, t(crossprod(B * w, A)))
grouped <- crossprod(A, weights = w, by = 1:2)
same(grouped[1, , ], grouped[3, , ])
same(grouped[1, 2, ], c(1.5, -0.75))
same(grouped[, 2:1, ], crossprod(A, B * w, by = 1:2))
same(grouped[, 2:1, ], aperm(crossprod(B, A * w, by = 1:2), c(2, 1, 3)))

## Multiplying the design entries first can overflow or underflow.
## Each signed weight brings the exact result back into range.
x <- c(2^600, 2^-600)
D <- design_matrix(cbind(x = x, y = -x))
A <- D[, c(1L, 2L, 1L)]
w <- c(2^-600, -2^600)
signs <- matrix(c(1, -1, 1, -1, 1, -1, 1, -1, 1), 3L)
grouped <- crossprod(A, A * w, by = 1:2)
same(grouped[, , 1], signs * 2^600)
same(grouped[, , 2], signs * -2^-600)
same(crossprod(A, weights = w), signs * 2^600)
options(old)
