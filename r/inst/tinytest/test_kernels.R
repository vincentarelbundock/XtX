if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# compare numbers to rounding, with NA/NaN in the same places
close_enough <- function(a, b, tol = 1e-10) {
    same_numbers(as.matrix(a), as.matrix(b), tol)
}

check_design <- function(D, info) {
    X <- as.matrix(D)
    p <- ncol(X)
    n <- nrow(X)
    b <- rnorm(p)
    B <- matrix(rnorm(2 * p), p)
    w <- rnorm(n)
    W <- matrix(rnorm(3 * n), n)
    V <- crossprod(matrix(rnorm(p * p), p))
    g <- sample(c("a", "b", "c"), n, TRUE)
    expect_true(close_enough(D %*% b, X %*% b), info = paste(info, "mult"))
    expect_true(close_enough(D %*% B, X %*% B), info = paste(info, "mult matrix"))
    expect_true(close_enough(crossprod(D, w), crossprod(X, w)), info = paste(info, "crossprod"))
    expect_true(close_enough(crossprod(D, W), crossprod(X, W)), info = paste(info, "crossprod matrix"))
    expect_true(close_enough(design_statistic(w * D, "sum", by = g), rowsum(w * X, g)), info = paste(info, "rowsum"))
    expect_true(close_enough(colSums(D), colSums(X)), info = paste(info, "colSums"))
    expect_true(close_enough(rowMeans(D), rowMeans(X)), info = paste(info, "rowMeans"))
    expect_true(close_enough(quadratic_diagonal(D, V), rowSums((X %*% V) * X)), info = paste(info, "quad"))
    expect_true(close_enough(crossprod(D), crossprod(X)), info = paste(info, "gram"))
    expect_true(close_enough(crossprod(D, w * D), crossprod(X, w * X)), info = paste(info, "weighted gram"))
    expect_true(close_enough(crossprod(w * D), crossprod(w * X)), info = paste(info, "scaled gram"))
}

# crossproducts of two different designs
set.seed(5)
d <- fuzz_data(300, special = TRUE)
for (fo in list(y ~ x1 * f1 + f2, y ~ poly(z, 3) * ch + m:lg, ~ 0 + x1:x2:f1)) {
    D0 <- design_matrix(fo, d)
    D1 <- design_matrix(D0, transform(d, x1 = x1 + 1, z = z * 1.1))
    X0 <- as.matrix(D0)
    X1 <- as.matrix(D1)
    w <- rnorm(nrow(d))
    expect_true(close_enough(crossprod(D0, D1), crossprod(X0, X1)), info = deparse(fo))
    expect_true(close_enough(crossprod(D1 - D0, w * D0), crossprod(X1 - X0, w * X0)), info = deparse(fo))
    expect_true(close_enough(crossprod(D1 - D0), crossprod(X1 - X0)), info = deparse(fo))
}

set.seed(4)
d <- fuzz_data(400, special = TRUE)
forms <- list(
    y ~ x1 * f1 + f2,
    ~ 0 + f1:f2:o1,
    y ~ poly(z, 3) * ch + m:lg,
    y ~ splines::ns(z, 3):f2 + i1,
    ~1,
    ~ 0 + x1:x2:f1,
    y ~ f1 * f2,
    y ~ x1 + y
)
for (fo in forms) {
    D <- suppressWarnings(design_matrix(fo, d, contrasts.arg = list(f2 = "contr.sum", o1 = "contr.helmert")))
    check_design(D, deparse(fo))
}

# NA factor codes and non-finite numerics (plan with na.pass)
dn <- fuzz_data(300, special = TRUE, na = TRUE)
p <- design_matrix(y ~ x1 * f1 + x2:o1 + ch, dn[stats::complete.cases(dn), ])
D <- design_matrix(p, dn)
expect_true(anyNA(as.matrix(D)))
check_design(D, "NA rows")

# Check each thread setting against the dense design, and each repeated
# call against the first call at that same setting.
old <- design_threads()
big <- fuzz_data(6500)
form <- y ~ x1 * f1 + poly(z, 2) + ch
D <- design_matrix(form, big)
X <- model.matrix(form, big)
b <- rnorm(ncol(D))
V <- crossprod(matrix(rnorm(ncol(D)^2), ncol(D)))
prediction <- product_reference(X, b)
diagonal <- quad_reference(X, V)
for (nt in c(1L, 4L)) {
    design_threads(nt)
    m <- D %*% b
    q <- quadratic_diagonal(D, V)
    expect_true(within_roundoff(m, prediction))
    expect_true(within_roundoff(q, diagonal))
    expect_true(strict_identical(m, D %*% b))
    expect_true(strict_identical(q, quadratic_diagonal(D, V)))
}
design_threads(old)

# Jacobians
set.seed(5)
tr <- fuzz_data(500, special = FALSE)
p <- design_matrix(y ~ x1 * f1 + poly(z, 2) + ch, tr)
X0 <- design_matrix(p, tr)
X1 <- design_matrix(p, transform(tr, x1 = x1 + 1))
s0 <- runif(500)
s1 <- runif(500)
J <- s1 * X1 - s0 * X0
Jd <- as.matrix(J)
expect_true(close_enough(Jd, s1 * as.matrix(X1) - s0 * as.matrix(X0)))
expect_identical(dim(J), dim(X0))
expect_identical(colnames(J), colnames(X0))
check_design(J, "jacobian")
J1 <- s0 * X0
check_design(J1, "jacobian one design")
expect_stdout(print(J), "combination of two designs")

# dense fallback: non-formula objects
fit <- stats::lm(y ~ i1 + f1, data = tr)
Dd <- XtX:::xtx_dense_design(stats::model.matrix(fit))
expect_identical(Dd$path, "dense")
check_design(Dd, "dense fallback")
check_design(s0 * Dd, "dense jacobian")

# Check each predictor alone and as a column of a matrix of predictors.
# Keep the same coefficients and row scales for every thread count.
set.seed(5)
dm <- fuzz_data(300, special = TRUE)
Dm <- design_matrix(~ x1 * f1 + f2 + m, dm)
Bm <- matrix(rnorm(ncol(Dm) * 7), ncol(Dm))
Jm <- runif(300) * Dm - Dm
for (Z in list(Dm, Jm)) {
    ref <- product_reference(as.matrix(Z), Bm)
    for (nt in c(1L, 4L)) {
        design_threads(nt)
        together <- Z %*% Bm
        by_column <- vapply(seq_len(ncol(Bm)), function(k) drop(Z %*% Bm[, k]), numeric(nrow(Z)))
        expect_true(within_roundoff(together, ref), info = paste("threads", nt))
        expect_true(within_roundoff(by_column, ref), info = paste("threads", nt))
        expect_true(strict_identical(together, by_column), info = paste("selection, threads", nt))
        expect_true(strict_identical(together, Z %*% Bm))
    }
}
design_threads(1)

# A plan can be saved after use and reused with a data set whose level codes differ.
d <- data.frame(f = factor(rep(letters[1:3], 4)), x = seq_len(12))
plan <- design_matrix(~ f * x, d, contrasts.arg = list(f = "contr.sum"))
D <- design_matrix(plan, d)
beta <- seq_len(ncol(D))
invisible(D %*% beta)
restored <- unserialize(serialize(plan, NULL))
nd <- transform(d, f = rev(f))
D <- design_matrix(restored, nd)
ref <- unname(stats::model.matrix(~ f * x, nd, contrasts.arg = list(f = "contr.sum")) %*% beta)
expect_identical(D %*% beta, ref)

# Two Jacobians. The coerced integer columns must survive the grouped product.
E <- design_matrix(restored, d)
group <- rep(1:2, 6)
xy <- XtX:::xtx_gram_sel(2 * D - E, 2 * E - D, codes = group, G = 2L)
X <- as.matrix(D)
Z <- as.matrix(E)
for (i in 1:2) {
    rows <- group == i
    expected <- crossprod((2 * X - Z)[rows, ], (2 * Z - X)[rows, ])
    expect_identical(unname(xy[, , i]), unname(expected))
}
design_threads(old)
