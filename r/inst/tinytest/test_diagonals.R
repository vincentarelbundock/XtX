## bilinear_diagonal() and gram_diagonal() (xtx#2yxj, xtx#aj6q): dense
## oracles, the edge cases of TODO-improvements (signed weights, scaled and
## combined designs, duplicated rows, empty levels, zero columns, overflow,
## non-finite values), remote designs. The random representations are in
## test_differential.R.
if (!at_home()) exit_file("at home only: not run on CRAN")
source("helpers.R")
library(XtX)

op_matprod <- options(matprod = "internal")
set.seed(42)
n <- 120
d <- data.frame(x = round(rnorm(n), 3), z = round(runif(n, 0.5, 3), 3),
                f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c", "d")),
                g = factor(sample(c("u", "v", "w"), n, TRUE)), w = round(rnorm(n), 3))
mm <- function(fo, data = d, ...) { X <- model.matrix(fo, data, ...); attr(X, "assign") <- attr(X, "contrasts") <- NULL; X }

## ---------------------------------------------------------------------------
## bilinear_diagonal()
## ---------------------------------------------------------------------------

## a hand-computed example that catches a transposed V or swapped arguments
dh <- data.frame(a = c(1, 3), b = c(2, 4), u = c(1, 0), v = c(0, 1), k = c(1, 1))
Xh <- design_matrix(~ 0 + a + b, dh)
Yh <- design_matrix(~ 0 + u + v + k, dh)
Vh <- matrix(1:6, 2, byrow = TRUE)
expect_identical(bilinear_diagonal(Xh, Vh, Yh), c(24, 59))
expect_identical(bilinear_diagonal(Yh, t(Vh), Xh), c(24, 59))
expect_error(bilinear_diagonal(Xh, t(Vh), Yh), "3 rows")

## rectangular, different encodings of the same rows
D1 <- design_matrix(~ x * f, d)
D2 <- design_matrix(~ z + g + x:g, d, contrasts.arg = list(g = "contr.sum"))
X1 <- mm(~ x * f)
X2 <- mm(~ z + g + x:g, contrasts.arg = list(g = "contr.sum"))
V <- matrix(round(rnorm(ncol(D1) * ncol(D2)), 3), ncol(D1))
ref <- unname(rowSums((X1 %*% V) * X2))
expect_equal(bilinear_diagonal(D1, V, D2), ref)
## swapping the designs and transposing V
expect_equal(bilinear_diagonal(D2, t(V), D1), ref)
## the quadratic special case: the same object, or an equal design
V1 <- matrix(round(rnorm(ncol(D1)^2), 3), ncol(D1))
expect_identical(bilinear_diagonal(D1, V1, D1), quadratic_diagonal(D1, V1))
expect_equal(bilinear_diagonal(D1, V1, design_matrix(~ x * f, d)), quadratic_diagonal(D1, V1))
## a symmetric V: polarization with the quadratic forms of D1 + D0 and D1 - D0
D0 <- within(D1, x <- x * 2)
S1 <- crossprod(V1)
pol <- (quadratic_diagonal(D1 + D0, S1) - quadratic_diagonal(D1 - D0, S1)) / 4
expect_equal(bilinear_diagonal(D1, S1, D0), pol)
## scaled rows, a combination and a column subset on either side
s <- round(runif(n, -2, 2), 2)
expect_equal(bilinear_diagonal(s * D1, V, D2), s * ref)
expect_equal(bilinear_diagonal(D1, V, s * D2), s * ref)
J <- within(D1, x <- x + 1) - D1
XJ <- unname(as.matrix(J))
expect_equal(bilinear_diagonal(J, V, D2), unname(rowSums((XJ %*% V) * X2)))
expect_equal(bilinear_diagonal(D2, t(V), 2 * J), 2 * unname(rowSums((XJ %*% V) * X2)))
cols <- c(2, 5, 5)
expect_equal(bilinear_diagonal(D1[, cols], V[cols, ], D2), unname(rowSums((X1[, cols] %*% V[cols, ]) * X2)))
expect_equal(bilinear_diagonal(D1[, cols], V[cols, 1:3], D2[, 1:3]),
             unname(rowSums((X1[, cols] %*% V[cols, 1:3]) * X2[, 1:3])))
## plain matrices
expect_equal(bilinear_diagonal(X1, V, D2), ref)
expect_equal(bilinear_diagonal(D1, V, X2), ref)
expect_equal(bilinear_diagonal(X1, V, X2), ref)
## duplicated rows and an unused level (a zero column)
rows <- c(1, 1, 5, 2, 5)
expect_equal(bilinear_diagonal(D1[rows, ], V, D2[rows, ]), ref[rows])
expect_true(all(X1[, "fd"] == 0))
## errors
expect_error(bilinear_diagonal(D1, V, D2[1:10, ]), "same rows")
expect_error(bilinear_diagonal(D1, V[, -1], D2))
Vbad <- V
Vbad[1] <- Inf
expect_error(bilinear_diagonal(D1, Vbad, D2))
## non-finite entries: the NaN and Inf of rowSums((X %*% V) * Y)
dn <- data.frame(x = c(1, Inf, NaN, NA, 2), f = factor(c("a", "b", "a", "b", "b")), z = c(1, 0, 2, 3, 0))
op <- options(na.action = "na.pass")
E1 <- design_matrix(~ x * f, dn)
E2 <- design_matrix(~ z + f, dn)
options(op)
Xe1 <- unname(as.matrix(E1))
Xe2 <- unname(as.matrix(E2))
Ve <- matrix(c(1, 0, 2, 0, -1, 1, 0, 3, 0, 1, 1, -2), 4)
expect_identical(is.na(bilinear_diagonal(E1, Ve, E2)), is.na(rowSums((Xe1 %*% Ve) * Xe2)))
expect_equal(bilinear_diagonal(E1, Ve, E2), rowSums((Xe1 %*% Ve) * Xe2))
expect_equal(bilinear_diagonal(E2, t(Ve), E1), rowSums((Xe2 %*% t(Ve)) * Xe1))
## entries whose products overflow: every column of both rows, as the dense product
db <- data.frame(x = c(1e300, 1), z = c(0, 1))
B1 <- design_matrix(~ x, db)
B2 <- design_matrix(~ z, db)
Vb <- matrix(c(0, 10, 1, 0), 2)
expect_identical(bilinear_diagonal(B1, Vb, B2), rowSums((unname(as.matrix(B1)) %*% Vb) * unname(as.matrix(B2))))
## threads: the same values (rows split among the threads, any number of rows)
big <- data.frame(x = rnorm(300), f = factor(sample(letters, 300, TRUE)), z = runif(300))
G1 <- design_matrix(~ x * f, big)
G2 <- design_matrix(~ z + f, big)
Vg <- matrix(rnorm(ncol(G1) * ncol(G2)), ncol(G1))
op <- options(xtx.threads = 1)
b1 <- bilinear_diagonal(G1, Vg, G2)
options(xtx.threads = 4)
expect_identical(bilinear_diagonal(G1, Vg, G2), b1)
options(op)

## ---------------------------------------------------------------------------
## gram_diagonal()
## ---------------------------------------------------------------------------

w <- d$w  # (signed)
expect_equal(gram_diagonal(D1), colSums(X1^2))
expect_equal(gram_diagonal(D1, w), colSums(w * X1^2))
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
D3 <- design_matrix(~ g, d, contrasts.arg = list(g = "contr.helmert"))
X3 <- mm(~ g, contrasts.arg = list(g = "contr.helmert"))
expect_equal(gram_diagonal(D3, w), colSums(w * X3^2))
## scaled rows (s^2 w), a combination (rows added before squaring), a column subset, a row subset with duplicates
expect_equal(gram_diagonal(s * D1, w), colSums(w * (s * X1)^2))
expect_equal(gram_diagonal(J, w), colSums(w * XJ^2), check.attributes = FALSE)
expect_equal(gram_diagonal(s * J, w), colSums(w * (s * XJ)^2), check.attributes = FALSE)
expect_equal(gram_diagonal(D1[, c(3, 1, 3)], w), colSums(w * X1[, c(3, 1, 3)]^2))
expect_identical(names(gram_diagonal(D1[, c(3, 1, 3)])), colnames(D1)[c(3, 1, 3)])
expect_equal(gram_diagonal(D1[rows, ], w[rows]), colSums(w[rows] * X1[rows, ]^2))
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
expect_identical(gram_diagonal(design_matrix(~ x, d)[0, ]), c(`(Intercept)` = 0, x = 0))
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
for (wn in list(c(0, 1, 1), c(1, Inf, 1), c(1, NA, 1), c(1, NaN, 1)))
    expect_identical(is.na(unname(gram_diagonal(Dn, wn))), is.na(colSums(Xn * (wn * Xn))), info = deparse(wn))
expect_identical(unname(gram_diagonal(Dn, c(1, Inf, 1))), colSums(Xn * (c(1, Inf, 1) * Xn)))
expect_error(gram_diagonal(D1, w[-1]))
## threads: the same values up to the order of the partial sums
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
    by_id <- function(col, name) {
        fr <- as.data.frame(col, keep = "id")
        fr[[name]][match(dr$id, fr$id)]
    }
    R1 <- design_matrix(~ x * f, con, table = "d", xlev = list(f = levels(d$f)))
    R2 <- design_matrix(~ z + g, con, table = "d")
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
    ## bilinear: the same remote design, scaled rows, column subsets
    Vs <- matrix(round(rnorm(ncol(R1)^2), 3), ncol(R1))
    expect_equal(by_id(bilinear_diagonal(R1, Vs, "w" * R1), ".bilinear"), unname(rowSums((X1 %*% Vs) * (w * X1))))
    expect_equal(by_id(bilinear_diagonal(R1[, 1:4], Vs[1:4, 2:5], R1[, 2:5]), ".bilinear"),
                 unname(rowSums((X1[, 1:4] %*% Vs[1:4, 2:5]) * X1[, 2:5])))
    expect_error(bilinear_diagonal(R1, matrix(1, ncol(R1), ncol(R2)), R2), "same remote design")
    expect_error(bilinear_diagonal(R1, matrix(1, ncol(R1), ncol(D2)), D2), "same remote design")
    test_con_done(con)
}

options(op_matprod)
