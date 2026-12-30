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
## 2 blocks of 2048 rows and 627, on two threads (chunks of at least 64
## rows; 8192 by default, XtX:::xtx_min_chunk_rows()).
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
D <- design_matrix(~ x + f, d)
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
expect_identical(quadratic_diagonal(D, V), q)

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
    expect_equal(XtX:::xtx_struct_mult(D, B), unname(as.matrix(D) %*% B))
}

## Designs whose dense matrix takes several times the memory that R may use here: an operation that builds it is an
## error, not only slower. The data are integers, so that every sum is exact, and the answers are identities that need
## no matrix: the adjoint, t(b) G b as a sum over the rows, and the sum over a partition of the rows.
local({
    set.seed(5)
    n <- 60000L
    d <- data.frame(f = gl(4000L, 1L, n), h = factor(sample(3000L, n, TRUE), 1:3000), x = sample(-3:3, n, TRUE) * 1)
    few <- data.frame(f = factor(sample(800L, n, TRUE), 1:800), k = factor(sample(3L, n, TRUE), 1:3), x = d$x)
    y <- sample(-5:5, n, TRUE) * 1
    w <- sample(0:3, n, TRUE) * 1
    key <- sample(3L, n, TRUE)
    invisible(gc())
    cap <- mem.maxVSize()
    ## R ignores a limit below the size that triggers its next collection, which stays large for a few collections
    ## after another file used much memory in this process.
    for (i in 1:100) if ((used <- gc())[2L, 4L] < used[2L, 2L] + 250) break
    mem.maxVSize(used[2L, 2L] + 250) # (MB; the dense matrices take 3200 and 730)
    on.exit(mem.maxVSize(cap))
    expect_error(matrix(0, n, 1000L), "memory|allocate")

    D <- design_matrix(~ f + h + x, d)
    b <- sample(-2:2, ncol(D), TRUE) * 1
    Db <- as.vector(D %*% b)
    level <- function(f, b) c(0, b)[as.integer(f)]
    expect_identical(Db, b[1L] + level(d$f, b[2:4000]) + level(d$h, b[4001:6999]) + d$x * b[7000L])
    Dy <- as.vector(crossprod(D, w * y))
    expect_identical(Dy[2:4000], as.vector(rowsum(w * y, d$f))[-1L])
    expect_identical(sum(Dy * b), sum(w * y * Db))
    expect_identical(as.vector(crossprod(w * D, y)), Dy)
    expect_identical(sum(colSums(D) * b), sum(Db))
    expect_identical(as.vector(design_statistic(D, "sum", by = key) %*% b), as.vector(rowsum(Db, key)))
    ## (the columns of dummies are their own squares)
    expect_identical(unname(gram_diagonal(D, w))[-7000L], unname(colSums(w * D))[-7000L])

    D <- design_matrix(~ f * x + k, few)
    b <- sample(-2:2, ncol(D), TRUE) * 1
    G <- crossprod(D, weights = w)
    expect_identical(sum(b * (G %*% b)), sum(w * as.vector(D %*% b)^2))
    expect_identical(unname(diag(G)), unname(gram_diagonal(D, w)))
    expect_identical(as.vector(gram_operator(D, w)$mult(b)), as.vector(G %*% b))
    expect_identical(sum(b * (crossprod(D) %*% b)), sum(as.vector(D %*% b)^2))
    parts <- lapply(1:3, function(k) crossprod(D[key == k, ], weights = w[key == k]))
    expect_identical(Reduce(`+`, parts), G)
    again <- sample(n)
    expect_identical(crossprod(design_matrix(~ f * x + k, few[again, ]), weights = w[again]), G)
})
