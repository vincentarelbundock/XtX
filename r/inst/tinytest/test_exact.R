if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

old_threads <- design_threads()

# Fixed cases ------------------------------------------------------------
set.seed(1)
d <- fuzz_data(200)
fixed <- list(
    y ~ x1 * f1 + o1,
    ~ 0 + f1:x1 + poly(z, 3),
    y ~ (x1 + f1 + ch)^2 + lg,
    ~ log(z) + f1 %in% o1,
    y ~ splines::ns(z, 3) * f2,
    ~1,
    ~ 0 + f1,
    y ~ x1 + y,
    y ~ m * f1,
    y ~ m * f1 * f2,
    ~ 0 + ch:lg + i1
)
for (fo in fixed) {
    expect_true(
        same_outcome(
            capture(function() as.matrix(design_matrix(fo, d))),
            capture(function() stats::model.matrix(fo, d))
        ),
        info = deparse(fo)
    )
}

# Signed zeros, NaN payloads, Inf: bitwise, not just ==
d0 <- data.frame(x = c(-1.5, 2, NA, Inf, -0, NaN), f = factor(c("a", "b", "a", "b", "a", "b")))
mf0 <- stats::model.frame(~ x:f, d0, na.action = stats::na.pass)
expect_true(strict_identical(as.matrix(design_matrix(~ 0 + x:f, mf0)), stats::model.matrix(~ 0 + x:f, mf0)))
X0 <- as.matrix(design_matrix(~ 0 + x:f, mf0))
expect_true(any(X0 == 0 & 1 / X0 < 0, na.rm = TRUE)) # negative zeros are there

# R skips just the part of a name that does not fit. It reserves ten
# bytes for an unnamed matrix column even when its index has one digit.
dn <- data.frame(
    f = factor(1:4, labels = c("a", strrep("b", 4082), strrep("c", 4083), strrep("d", 4095))),
    m = I(matrix(1:8, 4))
)
expect_true(same_outcome(
    capture(function() as.matrix(design_matrix(~ 0 + f:m, dn))),
    capture(function() stats::model.matrix(~ 0 + f:m, dn))
))

# contrasts.arg, xlev, missing data argument
expect_true(strict_identical(
    as.matrix(design_matrix(y ~ f1 * o1, d, contrasts.arg = list(f1 = "contr.sum", o1 = stats::contr.treatment(3)))),
    stats::model.matrix(y ~ f1 * o1, d, contrasts.arg = list(f1 = "contr.sum", o1 = stats::contr.treatment(3)))
))
y <- d$y
x1 <- d$x1
f1 <- d$f1
expect_true(strict_identical(as.matrix(design_matrix(y ~ x1 + f1)), stats::model.matrix(y ~ x1 + f1)))

# terms object and an existing model frame
mf <- stats::model.frame(y ~ x1 * f2 + ch, d)
expect_true(strict_identical(
    as.matrix(design_matrix(attr(mf, "terms"), mf)),
    stats::model.matrix(attr(mf, "terms"), mf)
))

# Errors and warnings match stats
d1 <- d
d1$f1 <- factor(rep("a", nrow(d1)))
expect_true(same_outcome(
    capture(function() as.matrix(design_matrix(y ~ f1, d1))),
    capture(function() stats::model.matrix(y ~ f1, d1))
))
dc <- data.frame(y = 1:3, z = complex(real = 1:3, imaginary = 1))
expect_true(same_outcome(
    capture(function() as.matrix(design_matrix(y ~ z, dc))),
    capture(function() stats::model.matrix(y ~ z, dc))
))

# A fitted model alone: the design of its training rows, from its model
# frame; output = "matrix" is the matrix stats builds
fit <- stats::lm(y ~ i1 + f1, data = d)
expect_true(strict_identical(as.matrix(design_matrix(fit)), stats::model.matrix(fit)))
expect_false(identical(design_matrix(fit)$path, "dense"))
expect_true(strict_identical(design_matrix(fit, output = "matrix"), stats::model.matrix(fit)))

# Threads: same bits for several row chunks (of at least 32 rows here,
# 4096 by default: half of XtX:::xtx_min_chunk_rows())
big <- fuzz_data(300)
old_chunk <- XtX:::xtx_min_chunk_rows(64)
for (fo in list(y ~ x1 * f1 + o1 + poly(z, 2), ~ 0 + f2:ch + m:lg)) {
    ref <- stats::model.matrix(fo, big)
    for (th in c(1L, 3L)) {
        design_threads(th)
        expect_true(strict_identical(as.matrix(design_matrix(fo, big)), ref), info = paste(deparse(fo), th))
    }
}
# 1024 cells per worker, 16 columns. The final batch has just one row
# with either one or three threads. Check selected columns as well.
XtX:::xtx_min_chunk_rows(2)
batch_data <- data.frame(x = seq_len(193) / 7, f = factor(rep_len(1:8, 193)))
batch_design <- design_matrix(~ x * f, batch_data)
ref <- stats::model.matrix(~ x * f, batch_data)
for (th in c(1L, 3L)) {
    design_threads(th)
    expect_true(strict_identical(as.matrix(batch_design), ref))
    j <- c(16:1, 1L)
    expect_true(strict_identical(as.matrix(batch_design[, j]), ref[, j]))
}
# A single selected column now spans two full ranges and one last row.
# Exercise both factor encodings, integer conversion and matrix offsets.
i <- seq_len(2049L)
tall <- data.frame(i = i, f = factor(i %% 3L), m = I(cbind(i / 7, -i / 5)))
for (ca in list(NULL, list(f = contr.sum(3)))) {
    X <- design_matrix(~ i * f * m, tall, contrasts.arg = ca)
    ref <- stats::model.matrix(~ i * f * m, tall, contrasts.arg = ca)
    j <- c(rev(seq_len(ncol(ref))), 2L)
    expect_true(strict_identical(as.matrix(X[, j]), ref[, j]))
}
XtX:::xtx_min_chunk_rows(old_chunk)
design_threads(old_threads)

# Randomized comparison --------------------------------------------------
set.seed(20261125)
n_cases <- 300
ok <- logical(n_cases)
for (k in seq_len(n_cases)) {
    n <- sample(c(1, 2, 5, 30, 200), 1)
    dk <- fuzz_data(n, special = TRUE, na = stats::runif(1) < 0.3)
    fo <- fuzz_formula(response = stats::runif(1) < 0.7)
    ca <- fuzz_contrasts(dk)
    design_threads(sample(1:3, 1))
    a <- capture(function() as.matrix(design_matrix(fo, dk, contrasts.arg = ca)))
    b <- capture(function() stats::model.matrix(fo, dk, contrasts.arg = ca))
    ok[k] <- same_outcome(a, b)
    if (!ok[k]) {
        expect_true(ok[k], info = sprintf("case %d: %s", k, deparse(fo)))
    }
}
design_threads(old_threads)
expect_true(all(ok), info = sprintf("%d of %d random cases differ", sum(!ok), n_cases))

# Zero rows
d0 <- fuzz_data(5)[0, ]
for (fo in list(y ~ x1 * f1, ~ 0 + f2 + ch)) {
    expect_true(
        same_outcome(
            capture(function() as.matrix(design_matrix(fo, d0))),
            capture(function() stats::model.matrix(fo, d0))
        ),
        info = deparse(fo)
    )
}

# Regressions found by Roborev job 1262 (was test_review_regressions.R)
close_na <- function(a, b, tol = 1e-10) {
    a <- unname(as.matrix(a))
    b <- unname(as.matrix(b))
    identical(dim(a), dim(b)) &&
        identical(is.na(a), is.na(b)) &&
        identical(is.nan(a), is.nan(b)) &&
        isTRUE(all.equal(a[!is.na(a)], b[!is.na(b)], tolerance = tol))
}

# 1. A term with a zero-column matrix has no columns and writes nothing
d <- list(x = as.double(1:4), m = matrix(numeric(0), 4, 0))
attr(d, "row.names") <- c(NA_integer_, -4L)
class(d) <- "data.frame"
tt <- stats::terms(~ m:x + x)
attr(d, "terms") <- tt
# terms are reordered to x + m:x; m:x has no columns (R itself writes the
# x column of that term past the end of its matrix here)
X <- suppressWarnings(as.matrix(design_matrix(tt, d)))
expect_identical(dim(X), c(4L, 2L))
expect_identical(colnames(X), c("(Intercept)", "x"))
expect_identical(unname(X[, "x"]), as.double(1:4))
w <- capture(function() as.matrix(design_matrix(tt, d)))$warnings
expect_identical(w, "problem with term 2 in model.matrix: no columns are assigned")

# 2. The fast path evaluates the variables together, as model.frame() does
dd <- data.frame(x = rnorm(10), z = rnorm(10))
fo <- ~ I({
    z <- x + 1
    z
}) +
    z
p <- plan_of(fo, dd)
nd <- dd[3:6, ]
ref <- stats::model.matrix(
    p$terms,
    stats::model.frame(p$terms, nd, xlev = p$xlevels, na.action = stats::na.pass),
    contrasts.arg = p$contrasts
)
expect_true(strict_identical(as.matrix(design_matrix(p, nd)), ref))

# 3. Jacobian entries of the two designs are combined before products
d3 <- data.frame(a = c(2^54, 2^54), b = c(1, 1))
D3 <- design_matrix(~ 0 + a + b, d3)
J3 <- c(1, 1) * D3 - D3
expect_identical(drop(J3 %*% c(1, 1)), c(0, 0))
expect_identical(crossprod(J3, c(1, 1))[, 1], c(a = 0, b = 0))
expect_identical(quadratic_diagonal(J3, diag(2)), c(0, 0))

# 4. Non-finite weights reach every column, as 0 * NA does in the dense product
d4 <- data.frame(f = factor(c("a", "b", "a", "c")), x = c(1, 2, 3, 4))
D4 <- design_matrix(~ f + x, d4)
X4 <- as.matrix(D4)
for (bad in c(NA, Inf, NaN)) {
    w4 <- c(bad, 1, 2, 3)
    expect_true(close_na(crossprod(D4, w4), crossprod(X4, w4)), info = paste("weight", bad))
    expect_true(close_na(
        t(design_statistic(w4 * D4, "sum", by = c(1, 1, 2, 2))),
        cbind(crossprod(X4[1:2, ], w4[1:2]), crossprod(X4[3:4, ], w4[3:4]))
    ))
}

# 5. Non-finite scales give NaN where the dense Jacobian has Inf * 0
s5 <- c(Inf, 1, -Inf, 2)
J5 <- s5 * D4
expect_true(close_na(as.matrix(J5), s5 * X4))
b5 <- c(1, 2, 3, 4)
expect_true(close_na(J5 %*% b5, as.matrix(J5) %*% b5))
expect_true(close_na(crossprod(J5, rep(1, 4)), crossprod(as.matrix(J5), rep(1, 4))))
J5b <- rep(1, 4) * D4 + s5 * D4
expect_true(close_na(J5b %*% b5, as.matrix(J5b) %*% b5))

# 6. Products that overflow before meeting a zero contrast give NaN
d6 <- data.frame(x = c(1e200, 1, 2), z = c(1e200, 1, 3), f = factor(c("a", "b", "c")))
D6 <- design_matrix(~ x:z:f, d6)
X6 <- as.matrix(D6)
expect_true(any(is.nan(X6)))
b6 <- seq_len(ncol(X6))
expect_true(close_na(D6 %*% b6, X6 %*% b6))
expect_true(close_na(crossprod(D6, c(1, 2, 3)), crossprod(X6, c(1, 2, 3))))
d6b <- data.frame(x = c(1e300, 1), f = factor(c("a", "b")), g = factor(c("u", "v")))
D6b <- design_matrix(~ 0 + x:f:g, d6b, contrasts.arg = list(g = matrix(c(1e10, 0), 2, 1)))
X6b <- as.matrix(D6b)
expect_true(close_na(D6b %*% rep(1, ncol(X6b)), X6b %*% rep(1, ncol(X6b))))

# 7. The quadratic form of finite operands is exact when X V overflows, also
#    in an omitted column, where the host has 0 * Inf
d7 <- data.frame(f = factor(c("a", "b", "c")), x = c(1e300, 1, 1))
D7 <- design_matrix(~ 0 + f + x, d7)
X7 <- as.matrix(D7)
V7 <- matrix(1e10, 4, 4)
expect_true(close_na(quadratic_diagonal(D7, V7), c(Inf, 4e10, 4e10)))

# 8. Formula subclasses with their own method keep their dispatch, and
#    omitted arguments stay omitted
registerS3method("model.matrix", "xtx_test_formula", function(object) "custom method", envir = globalenv())
fo8 <- structure(y ~ x, class = c("xtx_test_formula", "formula"))
expect_identical(as.matrix(design_matrix(fo8)), "custom method")
expect_identical(design_matrix(fo8)$path, "dense")
fit <- stats::lm(x ~ z, data = dd)
expect_true(strict_identical(as.matrix(design_matrix(fit)), stats::model.matrix(fit)))

# 9. Zero-column dense designs keep their dimensions
fit0 <- stats::lm(x ~ 0, data = dd)
D9 <- XtX:::xtx_dense_design(stats::model.matrix(fit0))
expect_identical(dim(crossprod(D9, rep(1, 10))), c(0L, 1L))
expect_identical(dim(design_statistic(D9, "sum", by = rep(1:2, 5))), c(2L, 0L))
