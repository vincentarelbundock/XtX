# Products of numeric variables (x:y, poly(x, 2):f) are computed a block of
# rows at a time, for BLAS or beside the codes of factors. They have the same
# values as the columns of model.matrix(), and the same accuracy as a matrix.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

set.seed(41)
n <- 20011L
d <- data.frame(x = rnorm(n), y = rnorm(n), z = rexp(n), u = runif(n),
                f = gl(4L, 3L, n, labels = letters[1:4]), g = gl(7L, 1L, n))
w <- runif(n)
s <- rnorm(n)
Y <- cbind(rnorm(n), runif(n), d$x)
reference <- function(A, B) list(value = crossprod(A, B), absolute = crossprod(abs(A), abs(B)), terms = n)
plain <- function(x) unname(as.matrix(x))

formulas <- list(
    ~ x * y, ~ 0 + x:y, ~ x * y * z * u, ~ poly(x, 2):poly(y, 2):z,
    ~ x * y + f, ~ x:y:f, ~ 0 + x:y + f, ~ y:f:z:g, ~ x * y * f * g,
    # (the columns of a factor are not contiguous, or a numeric variable is between two factors)
    ~ poly(x, 2) * f, ~ f * poly(x, 2), ~ poly(x, 2):f:g, ~ f:g:poly(x, 2), ~ f:poly(x, 2):g
)
old <- options(xtx.threads = 1L)
for (contrast in c("contr.treatment", "contr.sum")) {
    was <- options(contrasts = c(contrast, "contr.poly"))
    for (fo in formulas) {
        M <- plain(model.matrix(fo, d))
        attributes(M) <- list(dim = dim(M))
        B <- matrix(rnorm(3L * ncol(M)), ncol(M))
        for (threads in c(1L, 3L)) {
            options(xtx.threads = threads)
            D <- design_matrix(fo, d)
            info <- paste(contrast, deparse(fo), threads)
            expect_true(within_roundoff(plain(crossprod(D)), reference(M, M)), info = info)
            expect_true(within_roundoff(plain(crossprod(D, weights = w)), reference(M, w * M)), info = info)
            expect_true(within_roundoff(plain(crossprod(D, weights = s)), reference(M, s * M)), info = info)
            expect_true(within_roundoff(plain(crossprod(D, Y)), reference(M, Y)), info = info)
            expect_true(within_roundoff(plain(crossprod(D, s)), reference(M, cbind(s, deparse.level = 0))), info = info)
            expect_true(within_roundoff(plain(D %*% B), product_reference(M, B)), info = info)
            expect_true(within_roundoff(plain(D %*% B[, 1L]), product_reference(M, B[, 1L, drop = FALSE])), info = info)
            expect_identical(crossprod(D), crossprod(D), info = info)
            # (a unit vector selects a column: its entries have the rounding of model.matrix())
            expect_true(all(D %*% diag(ncol(M)) == M), info = info)
            expect_true(all(D %*% diag(ncol(M))[, ncol(M)] == M[, ncol(M)]), info = info)
        }
    }
    options(was)
}

# Large products that cancel, in separate blocks and separate workers.
far <- c(1L, n %/% 2L, n)
e <- data.frame(x = numeric(n), y = numeric(n), z = 1, f = d$f)
e$x[far] <- c(2^30, 1, 2^30)
e$y[far] <- c(2^30, 1, -2^30)
for (threads in c(1L, 3L)) {
    options(xtx.threads = threads)
    for (fo in list(~ x:y, ~ x:y + f)) {
        D <- design_matrix(fo, e)
        info <- paste(deparse(fo), threads)
        at <- match("x:y", colnames(D))
        expect_equal(crossprod(D)[1L, at], 1, tolerance = 0, info = info)
        expect_equal(unname(colSums(D)[at]), 1, tolerance = 0, info = info)
        expect_equal(crossprod(D, cbind(e$z, 2 * e$z))[at, ], c(1, 2), tolerance = 0, info = info)
    }
}
D <- design_matrix(~ x:y, e)
expect_equal((D %*% cbind(c(2^60, -1), c(-2^60, 1)))[1L, ], c(0, 0), tolerance = 0)
expect_equal((D %*% cbind(c(2^60 + 256, -1), 0:1))[1L, ], c(256, 2^60), tolerance = 0)

# An infinite product of finite variables also multiplies the zeros of a
# factor. Products too small for BLAS keep their value.
h <- d
h$x[1:3] <- h$y[1:3] <- 1e200
for (fo in list(~ x * y, ~ x * y + f, ~ x:y:f)) {
    M <- plain(model.matrix(fo, h))
    attributes(M) <- list(dim = dim(M))
    D <- design_matrix(fo, h)
    want <- crossprod(M)
    got <- plain(crossprod(D))
    expect_identical(is.nan(got), is.nan(want), info = deparse(fo))
    expect_identical(got == Inf, want == Inf, info = deparse(fo))
}
h <- transform(d, x = x * 1e-120, y = y * 1e-60)
for (fo in list(~ x:y, ~ x:y + f)) {
    M <- plain(model.matrix(fo, h))
    attributes(M) <- list(dim = dim(M))
    D <- design_matrix(fo, h)
    V <- cbind(s, w) * 1e150
    expect_true(all(near_each(crossprod(D, V), crossprod(M, V), 1e-9)), info = deparse(fo))
}
options(old)
