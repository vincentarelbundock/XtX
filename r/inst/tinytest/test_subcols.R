if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# Column subsets: D[, j] is a design, the columns j of D. Every operation
# agrees with the same on the dense X[, j]: column by column results are
# those of D at the columns j; products that mix columns take zeros for the
# other columns, and rows where another column is not finite come from
# their dense rows.
same <- function(a, b) isTRUE(all.equal(a, b, check.attributes = FALSE))

set.seed(5)
n <- 80
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n) + 0.5,
    f = gl(4, 20),
    g = factor(sample(letters[1:3], n, TRUE)),
    w = runif(n)
)
D <- design_matrix(y ~ x * f + log(z) + g, d)
X <- as.matrix(D)
j <- c(1, 3, 5, 6, 9)
Ds <- D[, j]
Xs <- X[, j, drop = FALSE]
b <- seq_len(5) / 7
B <- matrix(seq_len(10) / 9, 5)
V <- crossprod(matrix(seq_len(25) / 13 - 1, 5))

expect_inherits(Ds, "xtx_sub")
expect_equal(dim(Ds), dim(Xs))
expect_equal(colnames(Ds), colnames(Xs))
expect_true(same(as.vector(D[, "x"]), d$x))
expect_identical(D[, seq_len(ncol(D))], D) # all columns: the design
expect_true(same(as.matrix(Ds[, c(2, 4)]), Xs[, c(2, 4)])) # a subset of a subset
expect_identical(class(Ds[, c(2, 4)]), "xtx_sub")
expect_true(same(as.matrix(Ds[1:5, ]), Xs[1:5, ]))
expect_true(same(as.matrix(D[1:5, j]), Xs[1:5, ]))

# products, sums, statistics
expect_true(same(crossprod(cbind(d$w, 1), Ds), crossprod(cbind(d$w, 1), Xs)))
expect_true(same(crossprod(D, Ds), crossprod(X, Xs)))
expect_true(same(crossprod(Ds, D), crossprod(Xs, X)))
expect_true(same(t(Ds) %*% d$y, t(Xs) %*% d$y))
expect_equal(rowSums(Ds), rowSums(Xs))
expect_equal(rowMeans(Ds), rowMeans(Xs))
expect_true(same(
    design_statistic(Ds, "mean", by = d$g, weights = d$w),
    design_statistic(Xs, "mean", by = d$g, weights = d$w)
))
expect_true(same(rowsum(Ds, d$g), rowsum(Xs, d$g)))
gg <- design_groups(Ds, d["g"])
expect_true(same(design_statistic(Ds, "sum", by = gg), rowsum(Xs, d$g)))
W <- Matrix::sparseMatrix(seq_len(n), rep(1:2, n / 2), x = d$w)
expect_true(same(crossprod(W, Ds), crossprod(as.matrix(W), Xs)))

# repeated columns, and the other kinds of index
expect_true(same(D[, c(2, 2, 3)] %*% 1:3, X[, c(2, 2, 3)] %*% 1:3))
expect_true(same(as.matrix(D[, -1]), X[, -1]))
expect_true(same(as.matrix(D[, colnames(X) == "x"]), X[, "x", drop = FALSE]))
expect_true(same(as.matrix(D[, "log(z)"]), X[, "log(z)", drop = FALSE]))

# arithmetic: scales and combinations of the parents, the same columns
expect_true(same(as.matrix(d$w * Ds), d$w * Xs))
expect_true(same(as.matrix(Ds / 2), Xs / 2))
expect_true(same(as.matrix(-Ds), -Xs))
D1 <- within(D, x <- x + 1)
expect_true(same(as.matrix(D1[, j] - Ds), as.matrix(D1)[, j] - Xs))
expect_inherits(within(Ds, x <- x + 1), "xtx_sub")
expect_true(same(as.matrix(within(Ds, x <- x + 1)), as.matrix(D1)[, j]))
expect_error(Ds + D, "subset alike")
expect_error(D[, 1:2] - D[, 2:3], "subset alike")
expect_error(Ds %*% Ds, "numeric")
expect_error(Ds * D, "between two design")

# the design of the model: variables, terms, new data
expect_true(same(with(Ds, x + 1), d$x + 1))
expect_equal(attr(terms(Ds), "term.labels"), attr(terms(D), "term.labels"))
expect_inherits(design_matrix(Ds, d[1:7, ]), "xtx_sub")
expect_true(same(as.matrix(design_matrix(Ds, d[1:7, ])), Xs[1:7, ]))
expect_true(same(design_matrix(Ds, d[1:7, ], output = "matrix"), Xs[1:7, ]))
expect_error(design_matrix(Ds, output = "plan"), "no plan")

# least squares; the columns of the coefficients that are not aliased
q <- qr(Ds)
q0 <- qr(Xs)
expect_equal(qr.coef(q, d$y), qr.coef(q0, d$y))
expect_equal(base::qr.coef(q, d$y), qr.coef(q0, d$y))
da <- transform(d, x2 = 2 * x)
fa <- lm(y ~ x + x2 + f, da)
keep <- !is.na(coef(fa))
Dk <- design_matrix(fa)[, keep]
expect_equal(drop(solve(crossprod(Dk), crossprod(Dk, da$y))), coef(fa)[keep])
expect_equal(solve(crossprod(Dk)) * sigma(fa)^2, vcov(fa)[keep, keep], check.attributes = FALSE)

# a value that is not finite in a column that is not selected (a matrix
# variable with NaN and Inf in one of its columns): the dense X[, j] has
# none, nor do the products
m <- cbind(a = rnorm(n), b = rnorm(n))
m[3, "b"] <- NaN
m[7, "b"] <- Inf
dn <- data.frame(x = rnorm(n))
dn$m <- m
Dn <- design_matrix(~ x + m, dn, na.action = stats::na.pass)
Xn <- as.matrix(Dn)
jn <- c("(Intercept)", "x", "ma")
expect_true(same(Dn[, jn] %*% c(1, 2, 3), Xn[, jn] %*% c(1, 2, 3)))
expect_true(all(is.finite(Dn[, jn] %*% c(1, 2, 3))))
expect_equal(rowSums(Dn[, jn]), rowSums(Xn[, jn]))
expect_true(same(quadratic_diagonal(Dn[, jn], diag(3)), rowSums(Xn[, jn]^2)))
expect_true(same(crossprod(Dn[, jn]), crossprod(Xn[, jn])))
expect_true(design_finite(Dn[, jn]))
expect_false(design_finite(Dn))
yn <- Xn[, "x"]^2
expect_equal(qr.coef(qr(Dn[, jn]), yn), qr.coef(qr(Xn[, jn]), yn))
# and where a selected column is not finite, as the dense product
expect_true(same(Dn[, c("x", "mb")] %*% c(1, 1), Xn[, c("x", "mb")] %*% c(1, 1)))

if (requireNamespace("duckdb", quietly = TRUE)) {
    con <- test_con()
    DBI::dbWriteTable(con, "d", d)
    R <- design_matrix(y ~ x * f + log(z) + g, con, table = "d")
    Rs <- R[, j]
    srt <- function(v) sort(as.vector(as.matrix(v)))
    expect_inherits(Rs, "xtx_sub")
    expect_true(same(crossprod(Rs), crossprod(Xs)))
    expect_true(same(crossprod(Rs, "w"), crossprod(Xs, d$w)))
    expect_true(same(crossprod(Rs, "w" * Rs), crossprod(Xs, d$w * Xs)))
    expect_true(same(colSums(Rs), colSums(Xs)))
    expect_true(same(srt(Rs %*% b), sort(drop(Xs %*% b))))
    expect_true(same(srt(rowSums(Rs)), sort(rowSums(Xs))))
    expect_true(same(srt(quadratic_diagonal(Rs, V)), sort(rowSums((Xs %*% V) * Xs))))
    expect_true(same(design_statistic(Rs, "sum", by = "g"), rowsum(Xs, d$g)))
    expect_true(same(crossprod(Rs[DBI::SQL("x > 0"), ]), crossprod(Xs[d$x > 0, ])))
    expect_true(same(srt(R[, "x"] %*% 1), sort(d$x)))
    qr_ <- qr(Rs)
    b_ <- XtX::qr.coef(qr_, "y")
    expect_equal(c(b_), qr.coef(q0, d$y))
    ## (as for the whole design)
    expect_equal(attr(b_, "moments")$h, crossprod(Xs, d$y), check.attributes = FALSE)
    expect_true(same(chol2inv(base::qr.R(qr_)), solve(crossprod(Xs))))
    Ms <- as.matrix(Rs)
    expect_true(same(Ms[order(Ms[, "log(z)"]), ], Xs[order(Xs[, "log(z)"]), ]))
    DBI::dbWriteTable(con, "small_x", data.frame(x = c(0.1, 0.1)))
    small <- design_matrix(~ 0 + x, con, table = "small_x")
    large <- quadratic_diagonal(small[, c(1, 1, 1)], diag(rep(7e307, 3)))
    expect_equal(srt(large) / 1e306, c(2.1, 2.1))
    cancel <- quadratic_diagonal(small[, c(1, 1)], diag(c(1e308, -1e308)))
    expect_equal(srt(cancel), c(0, 0))
    extreme <- 1e308 * matrix(c(1, -1, -1, 1), 2)
    expect_equal(srt(quadratic_diagonal(small[, c(1, 1)], extreme)), c(0, 0))
    test_con_done(con)
}

## a repeated column: entries and row scales each within range, their
## product squared beyond it: x s V s x overflows in the dense matrix
## (Inf - Inf) where summing V first would give 0 (roborev 1324)
local({
    D <- XtX:::as_design(matrix(c(1e90, 1), 2, dimnames = list(NULL, "x")))
    s <- c(1e40, 1)
    V <- diag(c(1e80, -1e80))
    for (E in list(s * D, s * D - D, s * (D - 0.5 * D))) {
        X <- unname(as.matrix(E))[, c(1, 1)]
        expect_identical(quadratic_diagonal(E[, c(1, 1)], V), rowSums((X %*% V) * X))
    }
    ## the product has the same attributes on both sides of the threshold
    D <- design_matrix(~x, data.frame(x = c(1, 2)))
    b <- matrix(c(1, 2), 2, dimnames = list(NULL, "b"))
    within <- D[, c(2, 2)] %*% b
    beyond <- D[, c(2, 2)] %*% (1e200 * b)
    expect_identical(attributes(within), attributes(beyond))
    expect_identical(beyond, unname(as.matrix(D))[, c(2, 2)] %*% (1e200 * b))
})

## columns of a design without column names (a numeric matrix without
## names): selected by number, as for the matrix
local({
    M <- matrix(c(1, 2, 3, 4, 5, 7), 3)
    D <- design_matrix(M)
    expect_identical(unname(as.matrix(D[, 2])), M[, 2, drop = FALSE])
    expect_identical(unname(as.matrix(D[, c(2, 1, 2)][, 3])), M[, 2, drop = FALSE])
    expect_identical(unname(as.matrix(D[, -1])), M[, 2, drop = FALSE])
    expect_error(D[, 3], "out of bounds")
    expect_error(D[, "x"], "No column")
})

## Collapse rows before columns. Keep the requested order when
## collapsing the two copies of the intercept would overflow.
local({
    D <- design_matrix(~x, data.frame(x = c(1, 1)))
    V <- matrix(c(1e16, -1e16, 1, 1), 2)
    expect_identical(quadratic_diagonal(D[, c(1, 1)], V), c(2, 2))
    V <- matrix(0, 3, 3)
    V[, 1] <- c(1e308, -1e308, 1e308)
    expect_identical(quadratic_diagonal(D[, c(1, 2, 1)], V), c(1e308, 1e308))
})

## Gather separate numeric terms in selection order across a panel boundary.
local({
    set.seed(97)
    X <- matrix(rnorm(139 * 41), 139)
    cols <- sample.int(41, 35)
    V <- matrix(rnorm(35 * 35), 35)
    D <- design_matrix(~ 0 + ., as.data.frame(X))
    A <- X[, cols]
    expect_equal(quadratic_diagonal(D[, cols], V), rowSums((A %*% V) * A))
})

## The projection fits, but the final multiplication overflows.
local({
    D <- design_matrix(matrix(1e180, 2, 2))
    V <- matrix(0, 3, 3)
    V[, 1] <- c(1, -1, 1e-18)
    expect_identical(quadratic_diagonal(D[, c(1, 2, 1)], V), c(Inf, Inf))
})

local({
    D <- design_matrix(~x, data.frame(x = c(1, 1)))
    V <- matrix(0, 3, 3)
    V[, 1] <- c(1e16, -1e16, 1)
    expect_identical(quadratic_diagonal(D[, c(1, 2, 1)], V), c(1, 1))
    V[, 1] <- c(1e110, -1e110, 1)
    expect_identical(quadratic_diagonal(D[, c(1, 2, 1)], V), c(1, 1))
    B <- design_matrix(matrix(1, 513, 1))[, rep(1L, 1024)]
    sizes <- integer()
    XtX:::xtx_sub_blocks(B, seq_len(513), function(r, Xc, pos) sizes <<- c(sizes, length(r)))
    expect_identical(sizes, c(256L, 256L, 1L))
    sizes <- integer()
    XtX:::xtx_sub_blocks(B[, 1:2], seq_len(513), function(r, Xc, pos) sizes <<- c(sizes, length(r)), 1024L)
    expect_identical(sizes, c(256L, 256L, 1L))
})

local({
    D <- design_matrix(~ 0 + a + b + c + d, data.frame(a = 1, b = 1, c = 1, d = Inf))
    V <- matrix(0, 3, 3)
    V[, 1] <- c(1e110, -1e110, 1)
    expect_identical(quadratic_diagonal(D[, c(1, 3, 2)], V), 1)
})

# the row names of repeated rows are made when they are read: every reader
# gets those of `[.data.frame`
local({
    d <- data.frame(y = rnorm(12), x = rnorm(12), f = gl(3, 4, labels = c("a", "b", "c")))
    named <- d
    rownames(named) <- paste0("r", 12:1)
    sorted <- d[order(d$x), ]
    for (dd in list(d, named, sorted)) {
        D <- design_matrix(~ x * f, dd)
        for (i in list(c(1L, 1L, 3L, 1L), rep(1:12, 2), c(5, 5, 2), 12:1, -1L, integer())) {
            E <- D[i, ]
            M <- model.matrix(~ x * f, dd[i, , drop = FALSE])
            attr(M, "contrasts") <- NULL
            same <- function(a, b) {
                attr(a, "contrasts") <- NULL
                expect_identical(a, b)
            }
            same(as.matrix(E), M)
            expect_identical(dimnames(E), dimnames(M))
            expect_identical(colnames(E[, 2:1]), colnames(M)[2:1])
            expect_identical(names(rowSums(E)), names(rowSums(M)))
            expect_identical(rownames(E[, 2]), rownames(M))
            same(as.matrix(2 * E), 2 * M[, , drop = FALSE])
            same(rbind(E, D), rbind(M, as.matrix(D)))
            if (length(i) == 4L) {
                again <- c(2L, 2L, 1L)
                expect_identical(rownames(E[again, ]), rownames(dd[i, ][again, ]))
                expect_identical(rownames(as.matrix(within(E, x <- 1))), rownames(M))
            }
        }
    }
})
