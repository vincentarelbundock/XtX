if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
d <- read.csv(system.file("golden", "scales.csv", package = "XtX"))
D <- design_matrix(~ 0 + x, d) * d$scale
expect_equal(as.numeric(crossprod(D)), sum(d$expected^2))
expect_equal(as.numeric(XtX:::quadratic_diagonal(D, matrix(1))), d$expected^2)
for (i in c(Inf, -Inf, 2^31, -2^31)) {
    expect_error(D[i, ], "integer range")
}
z <- seq_len(nrow(d))
mo <- list(xtx = crossprod(D), xty = crossprod(D, z))
expect_equal(as.numeric(mo$xtx), sum(d$expected^2))
expect_equal(as.numeric(mo$xty), sum(d$expected * z))

## Exact doubles for the C bounds. R can round decimal literals differently
## on platforms where long double is double (including Apple silicon).
scale_bounds <- c(0x1.dee7a4ad4b81fp-167, 0x1.11b0ec57e649ap+166) # 1e-50, 1e50
product_bounds <- c(0x1.bff2ee48e0530p-333, 0x1.249ad2594c37dp+332) # 1e-100, 1e100
s <- c(0, scale_bounds[1], -scale_bounds[2])
w <- c(-1, 1, 2)
expect_true(XtX:::xtx_can_fold(s, s, c(0, rev(product_bounds))))
## One representable double beyond each endpoint.
expect_false(XtX:::xtx_can_fold(s, 0x1.dee7a4ad4b81ep-167))
expect_false(XtX:::xtx_can_fold(s, 0x1.11b0ec57e649bp+166))
expect_false(XtX:::xtx_can_fold(s, s, 0x1.bff2ee48e052fp-333))
expect_false(XtX:::xtx_can_fold(s, s, 0x1.249ad2594c37ep+332))
expect_false(XtX:::xtx_can_fold(s, s, NaN))
expect_identical(XtX:::xtx_scale_product(s, s, w), (s * s) * w)
expect_identical(XtX:::xtx_scale_product(s, 2L), s * 2)
expect_identical(XtX:::xtx_scale_product(numeric(), 2L), numeric())
expect_error(XtX:::xtx_scale_product(s, w[1:2]), "length")

## A reduction must retain every lane and the tail, including when
## the rest of the vector consists entirely of signed zeros.
for (i in c(1:8, 4096:4099)) {
    v <- rep_len(c(0, -0), 4099)
    v[i] <- product_bounds[1]
    expect_true(XtX:::xtx_can_fold(NULL, NULL, v))
    for (value in c(NaN, Inf, -Inf, 0x1.bff2ee48e052fp-333, 0x1.249ad2594c37ep+332)) {
        v[i] <- value
        expect_false(XtX:::xtx_can_fold(NULL, NULL, v))
    }
}
