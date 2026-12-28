## gram_diagonal() (xtx#aj6q) and variances from combined designs: dense
## oracles, the edge cases of TODO-improvements (signed weights, scaled and
## combined designs, duplicated rows, empty levels, zero columns, overflow,
## non-finite values), remote designs. The random representations are in
## test_differential.R.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

op_matprod <- options(matprod = "internal")
set.seed(42)
n <- 120
d <- data.frame(
    x = round(rnorm(n), 3),
    z = round(runif(n, 0.5, 3), 3),
    f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c", "d")),
    g = factor(sample(c("u", "v", "w"), n, TRUE)),
    w = round(rnorm(n), 3)
)
mm <- function(fo, data = d, ...) {
    X <- model.matrix(fo, data, ...)
    attr(X, "assign") <- attr(X, "contrasts") <- NULL
    X
}

D1 <- design_matrix(~ x * f, d)
X1 <- mm(~ x * f)
D0 <- within(D1, x <- x * 2)
s <- round(runif(n, -2, 2), 2)
J <- within(D1, x <- x + 1) - D1
XJ <- unname(as.matrix(J))

## ---------------------------------------------------------------------------
## design_products(): the variances of a ratio and of a difference of two
## predictions, from one combination of the two designs
## ---------------------------------------------------------------------------

variance <- function(x, V) design_products(x, V = V, outputs = "diag_xvxt")$diag_xvxt
X0 <- unname(as.matrix(D0))
XX <- unname(X1)
S <- crossprod(matrix(rnorm(ncol(D1)^2), ncol(D1)))
v1 <- rowSums((XX %*% S) * XX)
v0 <- rowSums((X0 %*% S) * X0)
cv <- rowSums((XX %*% S) * X0)
b <- rnorm(ncol(D1))
e1 <- 20 + as.vector(D1 %*% b)
e0 <- 20 + as.vector(D0 %*% b)
expect_equal(variance((1 / e0) * D1 - (e1 / e0^2) * D0, S), v1 / e0^2 - 2 * e1 / e0^3 * cv + e1^2 / e0^4 * v0)
expect_equal(variance(D1 - D0, S), v1 + v0 - 2 * cv)
## the covariance itself (V symmetric)
expect_equal((variance(D1 + D0, S) - variance(D1 - D0, S)) / 4, cv)

## ---------------------------------------------------------------------------
## gram_diagonal()
## ---------------------------------------------------------------------------

w <- d$w # (signed)
expect_equal(gram_diagonal(D1, w), diag(crossprod(D1, w * D1)))
expect_identical(names(gram_diagonal(D1)), colnames(D1))
## a signed weighted sum can be negative
expect_true(any(gram_diagonal(D1, w) < 0) || all(colSums(w * X1^2) >= 0))
expect_equal(gram_diagonal(D1, -w), -gram_diagonal(D1, w))
## the unused level: a zero column; zero weights
expect_identical(unname(gram_diagonal(D1, w)["fd"]), 0)
expect_identical(unname(gram_diagonal(D1, numeric(n))), numeric(ncol(D1)))
## implicit contrasts are weighted counts; a numeric variable times an indicator, weighted squares by level
expect_equal(unname(gram_diagonal(D1, w)[c("fb", "fc")]), as.vector(tapply(w, d$f, sum)[c("b", "c")]))
expect_equal(unname(gram_diagonal(D1, w)["x:fb"]), sum((w * d$x^2)[d$f == "b"]))
## dense contrasts: the squares of their values
D3 <- design_matrix(~g, d, contrasts.arg = list(g = "contr.helmert"))
X3 <- mm(~g, contrasts.arg = list(g = "contr.helmert"))
expect_equal(gram_diagonal(D3, w), colSums(w * X3^2))
## scaled rows (s^2 w), a combination (rows added before squaring), a column subset, a row subset with duplicates
expect_equal(gram_diagonal(s * J, w), colSums(w * (s * XJ)^2), check.attributes = FALSE)
expect_identical(names(gram_diagonal(D1[, c(3, 1, 3)])), colnames(D1)[c(3, 1, 3)])
## the structured kernels (the squared design) and the row kernel agree
P1 <- design_matrix(~ poly(z, 2) * g + x:f, d, contrasts.arg = list(g = "contr.sum"))
Xp <- mm(~ poly(z, 2) * g + x:f, contrasts.arg = list(g = "contr.sum"))
gs <- gram_diagonal(s * P1, w)
op <- options(xtx.structured = FALSE)
expect_equal(gram_diagonal(s * P1, w), gs)
options(op)
expect_equal(gs, colSums(w * (s * Xp)^2))
## plain matrices, an empty design
expect_equal(gram_diagonal(X1, w), colSums(w * X1^2))
expect_identical(gram_diagonal(design_matrix(~x, d)[0, ]), c(`(Intercept)` = 0, x = 0))
## squares that overflow: w x x without an intermediate overflow, as crossprod(x, w * x)
dv <- data.frame(x = c(1e200, 2))
Dv <- design_matrix(~ 0 + x, dv)
expect_equal(unname(gram_diagonal(Dv, c(1e-300, 1))), 1e100 + 4)
expect_identical(unname(gram_diagonal(Dv, c(0, 1))), 4)
expect_identical(unname(gram_diagonal(Dv)), Inf)
expect_identical(unname(gram_diagonal(Dv, c(-1, 1))), -Inf)
## non-finite: an Inf entry with weight 0, an infinite or missing weight (it meets the zeros of its row)
op <- options(na.action = "na.pass")
Dn <- design_matrix(~ x + f, data.frame(x = c(Inf, 1, 2), f = factor(c("a", "b", "a"))))
options(op)
Xn <- unname(as.matrix(Dn))
for (wn in list(c(0, 1, 1), c(1, Inf, 1), c(1, NA, 1), c(1, NaN, 1))) {
    expect_identical(is.na(unname(gram_diagonal(Dn, wn))), is.na(colSums(Xn * (wn * Xn))), info = deparse(wn))
}
expect_identical(unname(gram_diagonal(Dn, c(1, Inf, 1))), colSums(Xn * (c(1, Inf, 1) * Xn)))
expect_error(gram_diagonal(D1, w[-1]), "weights")
## (the weights are `weights`, as in Python; xtx#yxcr)
expect_identical(names(formals(gram_diagonal)), c("x", "weights"))
expect_identical(gram_diagonal(D1, weights = w), gram_diagonal(D1, w))
## threads: the same values up to the order of the partial sums
big <- data.frame(x = rnorm(300), f = factor(sample(letters, 300, TRUE)), z = runif(300))
G1 <- design_matrix(~ x * f, big)
op <- options(xtx.threads = 1)
g1 <- gram_diagonal(G1, big$z)
options(xtx.threads = 4)
expect_equal(gram_diagonal(G1, big$z), g1, tolerance = 1e-13)
options(op)

## ---------------------------------------------------------------------------
## Remote designs
## ---------------------------------------------------------------------------

if (requireNamespace("duckdb", quietly = TRUE) && requireNamespace("DBI", quietly = TRUE)) {
    con <- test_con()
    dr <- transform(d, id = seq_len(n), w2 = abs(w))
    DBI::dbWriteTable(con, "d", dr, overwrite = TRUE)
    R1 <- design_matrix(~ x * f, con, table = "d", xlev = list(f = levels(d$f)))
    expect_equal(gram_diagonal(R1), colSums(X1^2))
    expect_equal(gram_diagonal(R1, "w"), colSums(w * X1^2))
    expect_equal(gram_diagonal(R1, DBI::SQL("w * 2")), colSums(2 * w * X1^2))
    expect_equal(gram_diagonal("w2" * R1, "w"), colSums(w * (abs(w) * X1)^2))
    expect_equal(gram_diagonal(R1[, c(3, 2, 3)], "w"), colSums(w * X1[, c(3, 2, 3)]^2))
    ## a matrix variable: parts of a term never share a column
    R3 <- design_matrix(~ poly(x, 2) * g, con, table = "d")
    X3 <- unname(as.matrix(design_matrix(~ poly(x, 2) * g, d)))
    expect_equal(unname(gram_diagonal(R3, "w")), colSums(w * X3^2))
    ## dense contrasts: squared
    R4 <- design_matrix(~ x * g, con, table = "d", contrasts.arg = list(g = "contr.helmert"))
    X4 <- mm(~ x * g, contrasts.arg = list(g = "contr.helmert"))
    expect_equal(gram_diagonal(R4, "w"), colSums(w * X4^2))
    test_con_done(con)
}

options(op_matprod)
