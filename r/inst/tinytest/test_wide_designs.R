if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
source("helpers.R")
set.seed(19)

## Partial fills must reproduce the full fill's arithmetic and dimnames,
## including repeated indices, missing codes and signed zeros.
d <- data.frame(x = c(0, -0, 2, 3, 4, 5), f = factor(rep(1:3, 2)), l = rep(c(TRUE, FALSE), 3), row.names = letters[1:6])
d$m <- I(cbind(d$x, d$x + 1))
D <- design_matrix(~ 0 + f + l:m:f + x:m, d, contrasts.arg = list(f = "contr.sum"))
bad <- d
bad$x[1:3] <- c(Inf, NA_real_, NaN)
bad$m[1:3, 2L] <- c(NA_real_, NaN, Inf)
bad$f[3:4] <- NA
bad$l[4:5] <- NA
Db <- design_matrix(D, bad)
for (x in list(D, Db, Db[integer(), ], -Db, d$x * D - Db)) {
    X <- as.matrix(x)
    for (j in list(integer(), c(1L, 1L), seq_len(ncol(x)), rev(seq_len(ncol(x))))) {
        expect_true(strict_identical(XtX:::xtx_design_columns(x[, j]), X[, j, drop = FALSE]))
    }
}

## Selected columns of an integer matrix, including a missing value.
d$m <- I(matrix(seq_len(60L), nrow(d)))
Di <- design_matrix(~ 0 + m + m:x, d)
d$m[3L, 2L] <- NA_integer_
Di <- design_matrix(Di, d)
j <- c(1L, 2L, 20L, 12L, 2L)
expect_true(strict_identical(as.matrix(Di[, j]), as.matrix(Di)[, j, drop = FALSE]))

## Integer labels far apart must cost space proportional to the rows.
g <- rep(c(1L, 1000003L), 3)
expect_equal(design_statistic(D, "sum", by = g), base::rowsum(as.matrix(D), g))
## A value common to both columns matches even if their other values would
## cause format() to choose different numbers of decimal places.
ids <- c(1, 1.25, 1, 2, 1.25, NA_real_)
lv <- data.frame(id = c(1, 2))
expect_identical(design_groups(D, list(id = ids), lv)$codes, match(ids, lv$id))
expect_error(design_groups(D, list(id = ids), data.frame(id = c(NA_real_, 2, NaN, 1))), "no missing values")
lv <- data.frame(id = c(2, 1))
for (ids in list(c(1L, NA_integer_, 2L, 3L, 1L, NA_integer_), c(1, NaN, 2, 3, 1, NA))) {
    matched <- design_groups(D, list(id = ids), lv)
    expect_identical(matched$codes, c(2L, NA_integer_, 1L, NA_integer_, 2L, NA_integer_))
    expect_identical(group_lookup(10 * 1:2, matched), c(20, NA, 10, NA, 20, NA))
}

## Partial last block, different widths, nontrivial numeric matrix terms:
## 2 blocks of 2048 rows and 627, on two threads (scheduling scale of 64
## rows, 8192 by default, XtX:::xtx_min_chunk_rows()).
n <- 4723L
old_chunk <- XtX:::xtx_min_chunk_rows(64)
d <- data.frame(x = rnorm(n), y = rnorm(n))
d$m <- I(matrix(rnorm(n * 8), n))
A <- design_matrix(~ x * m, d)
B <- design_matrix(~ 0 + m:y, d)
expected <- crossprod(as.matrix(A), as.matrix(B))
op <- options(xtx.threads = 1L)
expect_equal(crossprod(A, B), expected, tolerance = 1e-10)
options(xtx.threads = 2L)
expect_equal(crossprod(A, B), expected, tolerance = 1e-10)
options(op)
XtX:::xtx_min_chunk_rows(old_chunk)
short <- seq_len(257L)
expect_equal(
    crossprod(A[short, ], B[short, ]),
    crossprod(as.matrix(A)[short, ], as.matrix(B)[short, ]),
    tolerance = 1e-10
)

## Wide treatment-coded predictions give the same answer on a subset
## even when some levels are absent.
d <- data.frame(f = factor(rep(1:130, 4)), x = rnorm(520))
D <- design_matrix(~ x + f, d, contrasts.arg = list(f = "contr.treatment"))
p <- ncol(D)
V <- crossprod(matrix(rnorm(p^2), p))
q <- quadratic_diagonal(D, V)
X <- as.matrix(D)
expect_equal(q, unname(rowSums((X %*% V) * X)), tolerance = 1e-10)
i <- c(47L, 1L, 220L)
expect_identical(quadratic_diagonal(D[i, ], V), q[i])
V <- matrix(0, p, p)
V[1L, 1L] <- 1
q <- quadratic_diagonal(D, V)
V[1L, 3L] <- 2^60
V[3L, 1L] <- -2^60
expect_identical(q, rep(1, nrow(D)))
## X V rounds before the final product. Where the indicator is one,
## 1 - 2^60 rounds to -2^60, which cancels the other projection.
## Symmetrizing V first would incorrectly return one on those rows.
expected <- unname(1 - X[, 3L])
for (A in list(X, design_matrix(X), D)) expect_identical(quadratic_diagonal(A, V), expected)

## A small independent perturbation can be above or below the QR rank
## threshold although the Gram matrix admits a Cholesky factor.
for (eps in c(1, 1e-5, 1e-9, 0)) {
    d$z <- d$x + eps * rep(seq_len(4), each = 130)
    A <- design_matrix(~ x + z + f, d)
    a <- qr(A)
    b <- qr(as.matrix(A))
    expect_identical(a$rank, b$rank)
    expect_identical(a$pivot, b$pivot)
}

## A wide factor can select any coefficient with a signed weight. A
## second, dense contrast in the interaction exercises both mode orders.
d <- data.frame(f = gl(132, 2), g = gl(3, 1, 264), x = rnorm(264))
cm <- contr.treatment(132)
cm[8, ] <- -2 * cm[4, ]
cm[16, ] <- 0
for (fo in list(~ x * f * g, ~ x * g * f)) {
    D <- design_matrix(fo, d, contrasts.arg = list(f = cm, g = "contr.helmert"))
    X <- as.matrix(D)
    B <- matrix(rnorm(ncol(D) * 3L), ncol(D))
    for (b in list(B[, 1L], B, B[, integer(), drop = FALSE])) {
        expect_equal(D %*% b, unname(X %*% b), tolerance = 1e-12)
    }
}

## Identically sized contrast matrices can need different prediction kernels.
d <- data.frame(f = gl(4, 2))
for (contrast in c("contr.treatment", "contr.helmert")) {
    D <- design_matrix(~f, d, contrasts.arg = list(f = contrast))
    b <- seq_len(ncol(D))
    expect_equal(D %*% b, unname(as.matrix(D) %*% b))
    B <- cbind(b, -b)
    expect_equal(unname(D %*% B), unname(as.matrix(D) %*% B))
}

## Products of designs too wide to build, under a memory limit: see that file.
out <- new_process(c(
    sprintf("setwd(%s)", deparse(getwd())),
    "r <- as.data.frame(tinytest::run_test_file('wide_memory.R', at_home = TRUE, verbose = 0))",
    "bad <- r[!r$result, ]",
    "cat(sprintf('%s: %s', bad$call, bad$diff), sprintf('%d of %d', sum(r$result), nrow(r)), sep = '\\n')"
))
count <- strsplit(out[length(out)], " of ")[[1L]]
expect_true(length(count) == 2L && count[1L] == count[2L] && as.integer(count[2L]) > 10L, info = paste(out, collapse = "\n"))
