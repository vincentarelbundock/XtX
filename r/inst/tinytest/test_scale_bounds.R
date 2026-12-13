if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
d <- read.csv(system.file("golden", "scales.csv", package = "XtX"))
D <- design_matrix(~ 0 + x, d) * d$scale
expect_equal(as.numeric(crossprod(D)), sum(d$expected^2))
expect_equal(as.numeric(quadratic_diagonal(D, matrix(1))), d$expected^2)
for (i in c(Inf, -Inf, 2^31, -2^31)) {
    expect_error(D[i, ], "integer range")
}
z <- seq_len(nrow(d))
mo <- augmented_gram(D, z)
expect_equal(as.numeric(mo$xtx), sum(d$expected^2))
expect_equal(as.numeric(mo$xty), sum(d$expected * z))

s <- c(0, 1e-50, -1e50)
w <- c(-1, 1, 2)
expect_true(XtX:::xtx_can_fold(s, s, c(0, 1e100, 1e-100)))
expect_false(XtX:::xtx_can_fold(s, 1e-51))
expect_false(XtX:::xtx_can_fold(s, s, NaN))
expect_identical(XtX:::xtx_scale_product(s, s, w), (s * s) * w)
expect_identical(XtX:::xtx_scale_product(s, 2L), s * 2)
expect_identical(XtX:::xtx_scale_product(numeric(), 2L), numeric())
expect_error(XtX:::xtx_scale_product(s, w[1:2]), "length")
