if (!at_home()) exit_file("at home only: not run on CRAN")
## Compare the local kernel with group-wise reductions on replicated rows.
library(XtX)
kernel <- XtX:::xtx_group_stat_kernel
set.seed(270)
n <- 300L
codes <- sample.int(17L, n, replace = TRUE)
w <- sample(0:4, n, replace = TRUE)
x <- cbind(a = rnorm(n), b = sample(1:6, n, replace = TRUE), c = codes)
ref <- function(v, stat, weights) {
    vapply(seq_len(19L), function(k) {
        z <- v[codes == k]
        if (!is.null(weights)) z <- rep(z, weights[codes == k])
        if (stat == "nobs") return(sum(!is.na(z)))
        if (!length(z) || anyNA(z)) return(NA_real_)
        if (stat == "varying") return(as.numeric(min(z) != max(z)))
        if (stat %in% c("var", "sd") && any(!is.finite(z))) return(NA_real_)
        switch(stat, min = min(z), max = max(z), sd = stats::sd(z), var = stats::var(z))
    }, 0)
}
for (v in list(x, x > 0, matrix(as.integer(x), nrow = n), replace(x, 1:4, c(NA, NaN, Inf, -Inf)))) {
    for (stat in c("nobs", "varying", "min", "max", "var", "sd")) {
        expected <- apply(v, 2L, ref, stat = stat, weights = NULL)
        expect_equal(kernel(v, codes, 19L, stat), unname(expected))
        if (stat %in% c("var", "sd")) {
            weighted <- apply(v, 2L, ref, stat = stat, weights = w)
            expect_equal(kernel(v, codes, 19L, stat, w), unname(weighted))
        }
    }
}
expect_equal(kernel(c(1e16, 1e16 + 2), NULL, 1L, "var"), matrix(2))
expect_equal(kernel(c(NA, Inf, 4, 6), NULL, 1L, "var", c(0, 0, 2, 1)), matrix(4 / 3))
expect_equal(kernel(numeric(), integer(), 2L, "min"), matrix(NA_real_, 2L))
expect_equal(kernel(numeric(), integer(), 0L, "nobs"), matrix(0, 0L, 1L))
expect_error(kernel(1:2, c(1L, NA_integer_), 1L, "max"), "group index")
expect_error(kernel(1:2, 1:2, 1L, "sd"), "group index")
expect_error(kernel(1:2, NULL, 1L, "sd", 1), "weight dimensions")
## Finite individual frequencies can overflow the denominator together.
expect_error(kernel(c(0, 1), NULL, 1L, "var", rep(2^1023, 2)), "frequency")
expect_identical(kernel(c(0, 1), 1:2, 2L, "var", rep(2^1023, 2)), matrix(c(0, 0)))

## Values from rational arithmetic, rounded once: a large offset, a first value
## far from the others, squares out of the range of a double, weights.
near <- function(x, codes, G, stat, expected, w = NULL) {
    got <- kernel(x, codes, G, stat, w)[, 1L]
    expect_true(all(abs(got - expected) <= 4e-16 * abs(expected)), info = paste(stat, toString(got)))
}
v <- c(0.5, -1.25, 3, 2.75, -0.125)
u <- 8 * v # (integers: the sums are exact)
s2 <- (5 * sum(u^2) - sum(u)^2) / 20 / 64
near(v, NULL, 1L, "var", s2)
near(2^40 + v, NULL, 1L, "var", s2)
near(v * 2^560, NULL, 1L, "sd", sqrt(s2) * 2^560)
near(v * 2^-560, NULL, 1L, "sd", sqrt(s2) * 2^-560)
near(v * 2^-530, NULL, 1L, "var", s2 * 2^-1060)
near(c(2^50, v), NULL, 1L, "var", (6 * (2^100 + sum(v^2)) - (2^50 + sum(v))^2) / 30)
near(v, NULL, 1L, "var", (8 * sum(c(2, 0, 1, 4, 1) * v^2) - sum(c(2, 0, 1, 4, 1) * v)^2) / 56, c(2, 0, 1, 4, 1))
expect_identical(kernel(c(0.1, 0.1, 0.1), NULL, 1L, "var"), matrix(0))
expect_identical(kernel(c(1.5e308, -1.5e308), NULL, 1L, "sd"), matrix(Inf))
## sums out of range: the same finite value in every order of the rows
b <- 1e308 * c(0, 1, 1, -0.5, 1.5)
orders <- list(1:5, 5:1, c(2L, 1L, 3:5), c(4L, 5L, 2L, 3L, 1L), c(5L, 4L, 1:3))
for (f in list(NULL, c(1, 1, 1, 1, 1), c(3, 0, 2, 1, 5))) {
    k <- if (is.null(f)) rep(1, 5) else f
    u <- c(0, 2, 2, -1, 3)
    s <- 0.5e308 * sqrt((sum(k) * sum(k * u^2) - sum(k * u)^2) / (sum(k) * (sum(k) - 1)))
    for (o in orders) {
        near(b[o], NULL, 1L, "sd", s, f[o])
        ## beside a group in range, a constant one and one with a missing value
        got <- kernel(c(rbind(b[o], v, 1e308, c(b[o][-5], NA))), rep(1:4, 5), 4L, "sd", if (!is.null(f)) rep(f[o], each = 4))
        expect_true(abs(got[1L] / s - 1) < 4e-16 && identical(got[3L], 0) && is.na(got[4L]))
        expect_identical(got[2L], kernel(v, NULL, 1L, "sd", f[o])[1L])
    }
}
for (o in list(1:3, 3:1, c(2L, 1L, 3L))) near(c(0, 1e308, 1e308)[o], NULL, 1L, "sd", 1e308 / sqrt(3))
expect_identical(kernel(c(1.7e308, -1.7e308, -1.7e308, 1.7e308), NULL, 1L, "sd"), matrix(Inf))
## the first of 0 and -0
expect_identical(1 / kernel(c(0, -0), NULL, 1L, "min"), matrix(Inf))
expect_identical(1 / kernel(c(-0, 0), NULL, 1L, "max"), matrix(-Inf))
## several columns at a time, or one by one, and blocks of rows
n <- 9000L
x <- matrix(rnorm(n * 19L), n)
for (G in c(3L, 5000L)) {
    codes <- sample.int(G, n, replace = TRUE)
    f <- sample(0:2, n, replace = TRUE)
    for (stat in c("nobs", "varying", "min", "max", "var", "sd")) {
        one <- vapply(seq_len(19L), function(j) kernel(x[, j], codes, G, stat)[, 1L], numeric(G))
        expect_identical(kernel(x, codes, G, stat), one)
    }
    expect_equal(kernel(x, codes, G, "var", f), kernel(x[rep(seq_len(n), f), ], rep(codes, f), G, "var"), tolerance = 1e-14)
}
