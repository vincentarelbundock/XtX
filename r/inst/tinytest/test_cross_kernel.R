if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(1882)

# Products of two designs: the core chooses between the sums by cell of the
# pairs of terms and the entries of the rows. Every pair of designs must give
# the dense product, with and without weights.
n <- 600L
d <- data.frame(
    x = rnorm(n), z = 1e3 * rnorm(n), b = rnorm(n) > 0,
    f = factor(sample(letters[1:5], n, TRUE)), g = factor(sample(40L, n, TRUE)),
    h = factor(sample(3L, n, TRUE)), t = factor(rep_len(1:300, n)), u = factor(sample(300L, n, TRUE), levels = 1:300)
)
formulas <- list(
    ~x, ~ 0 + x, ~ x * f, ~ 0 + f:x, ~ z + h, ~ g * h, ~ poly(x, 3) + b, ~1, ~ f * h * x, ~ f:h + z:g,
    ~ x + t, ~ z + u
)
w <- runif(n)
s <- rnorm(n)
designs <- c(lapply(formulas, design_matrix, data = d), list(design_matrix(~ x + f, d, contrasts.arg = list(f = "contr.sum"))))
dense <- lapply(designs, as.matrix)
near <- function(got, a, b, w = 1) {
    scale <- crossprod(abs(a), abs(w * b)) + 1e-300
    identical(dimnames(got), list(colnames(a), colnames(b))) && max(abs(got - crossprod(a, w * b)) / scale) < 1e-13
}
for (i in seq_along(designs)) {
    ok <- vapply(seq_along(designs), function(j) {
        A <- designs[[i]]
        B <- designs[[j]]
        near(crossprod(A, B), dense[[i]], dense[[j]]) &&
            near(crossprod(A, B, weights = w), dense[[i]], dense[[j]], w) &&
            near(crossprod(s * A, B), s * dense[[i]], dense[[j]]) &&
            near(crossprod(s * A, w * B), s * dense[[i]], w * dense[[j]])
    }, NA)
    expect_true(all(ok), info = paste("design", i, "with", toString(which(!ok))))
}

# The same design with a scale is the symmetric product
D <- designs[[3L]]
expect_identical(unname(crossprod(D, w * D)), unname(t(crossprod(D, w * D))))

# Extreme scales and columns still give the product in its original order.
expect_true(near(crossprod(1e200 * designs[[1L]], w * D), 1e200 * dense[[1L]], w * dense[[3L]]))
big <- design_matrix(~x, transform(d, x = 1e200 * x))
expect_true(near(crossprod(s * big, w * D), s * as.matrix(big), w * dense[[3L]]))

# Two finite scales fold into a single signed weight. Keep the residual.
unit <- design_matrix(~ 0 + x, data.frame(x = rep(1, 3)))
signed <- c(2^61, 2, -2^61)
expect_identical(as.vector(crossprod(.5 * unit, signed * unit)), 1)
expect_identical(as.vector(crossprod(.5 * unit, signed * unit, by = rep(1L, 3L))), 1)

# The payload of a missing rectangular product can depend on operand order.
M <- matrix(c(NA_real_, NaN, Inf, 2), nrow = 1L)
W <- matrix(c(NaN, NA_real_, 0, 3, 1), nrow = 1L)
X <- design_matrix(M)
expect_identical(as.vector(crossprod(X, W)), as.vector(base::crossprod(M, W)))
expect_identical(as.vector(crossprod(W, X)), as.vector(base::crossprod(W, M)))

# Dense diagonals preserve finite cancellation and R's missing payloads.
M <- cbind(unit = rep(1, 3), missing = c(1, NA_real_, NaN), nan = c(1, NaN, 0))
wdiag <- c(2^60, 1, -2^60)
ref <- c(unit = 1, missing = sum(M[, 2] * (wdiag * M[, 2])), nan = NaN)
expect_identical(gram_diagonal(M, wdiag), ref)
expect_identical(gram_diagonal(design_matrix(M), wdiag), ref)
expect_identical(unname(gram_diagonal(unit, wdiag)), 1)

d$x[3L] <- NaN
op <- options(na.action = "na.pass")
bad <- design_matrix(~x, d)
options(op)
expect_true(all(is.nan(crossprod(bad, designs[[3L]])["x", ])))

# No rows, and rows that do not correspond
none <- crossprod(D[0L, ], designs[[5L]][0L, ])
expect_equal(dim(none), c(ncol(D), ncol(designs[[5L]])))
expect_true(all(none == 0))
expect_error(crossprod(D, designs[[5L]][-1L, ]))

# Sums by group: the core declines tables that are much larger than the sums
fits <- function(D, G) .Call(XtX:::C_xtx_gsum_fits, D, G)
expect_true(fits(D, 10L))
expect_true(fits(design_matrix(~x, d), 2000000000L)) # (as large as the sums themselves)
two <- as.data.frame(lapply(c(a = 1, b = 2, c = 3, e = 4), function(k) factor(rep_len(rep(1:2, each = k), n))))
cells <- design_matrix(~ a * b * c * e, two)
expect_true(fits(cells, 1000L))
expect_false(fits(cells, 1000000L))
