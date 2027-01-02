if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)

# Compare the running width sum against explicit pairwise moment sizes. The
# coded levels count for factors with a matrix of contrasts (contrasts: its
# columns, 0 for indicators, which need none).
check_cap <- function(D, levels, numeric_width, contrasts) {
    width <- levels * numeric_width
    pairs <- outer(width, width)
    cap <- sum(pairs[lower.tri(pairs)]) +
        sum(levels * numeric_width^2) + sum(levels * contrasts)
    scan <- function(limit) .Call(XtX:::C_xtx_struct_ok, D, limit, NULL)
    ok <- function(limit) scan(limit)[[1L]]
    expect_false(ok(cap - 1))
    expect_true(ok(cap))
    # sums and products with vectors need the cells of each term only
    sums <- sum(width) + sum(levels * contrasts)
    expect_false(scan(sums - 1)[[2L]])
    expect_true(scan(sums)[[2L]])
    expect_true(ok(Inf))
    expect_equal(.Call(XtX:::C_xtx_struct_info, D), sum(numeric_width))
}
d <- data.frame(f = factor(rep(1:3, 2)), x = 1:6, z = 6:1)
d$u <- I(cbind(d$x, d$z))
check_cap(design_matrix(~ 0 + x + z, d), c(1, 1), c(1, 1), c(0, 0))
check_cap(design_matrix(~ 0 + f + x + f:x, d), c(3, 1, 3), c(1, 1, 1), c(0, 0, 0))
check_cap(design_matrix(~ 0 + f + u + f:u, d), c(3, 1, 3), c(1, 2, 2), c(0, 0, 0))
check_cap(design_matrix(~ f + x, d, contrasts.arg = list(f = "contr.sum")), c(1, 3, 1), c(1, 1, 1), c(0, 2, 0))

# An over-budget table cannot disqualify a row program or vice versa.
D <- design_matrix(~ x + f, d)
expect_true(.Call(XtX:::C_xtx_struct_ok, D, NULL, TRUE))
expect_false(any(.Call(XtX:::C_xtx_struct_ok, D, 0, TRUE)))
expect_true(XtX:::xtx_row_layout_ok(D))
bad <- design_matrix(~ x + f, transform(d, x = c(Inf, 2:6)))
expect_false(XtX:::xtx_row_layout_ok(bad))
