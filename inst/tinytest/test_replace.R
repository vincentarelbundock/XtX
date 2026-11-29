source("helpers.R")
library(xtx)

# design_replace(): the design of a model at other values of some of its
# variables, from the values of the variables of its model frame.
set.seed(91)
n <- 60L
d <- data.frame(y = rnorm(n), a = runif(n), z = rnorm(n), m = rep(0:1, 30), f = gl(3, 20),
                g = factor(sample(c("u", "v"), n, TRUE)))
fit <- lm(y ~ splines::ns(a, 3) * (f + z) + m * g, data = d)
D <- design_matrix(fit, newdata = d)
b <- coef(fit)
b[is.na(b)] <- 0
pv <- attr(terms(fit), "predvars")
ref_at <- function(nd) unname(stats::model.matrix(fit, data = nd))

# a spline basis at a single value, recycled to every row: the design of the
# data with that value, as model.matrix() builds it with the model's knots
for (a0 in c(0.1, 0.5, 0.93)) {
    basis <- eval(pv[[3L]], list(a = a0))
    Dr <- design_replace(D, list("splines::ns(a, 3)" = basis))
    nd <- transform(d, a = a0)
    expect_equal(unname(as.matrix(Dr)), ref_at(nd), tolerance = 1e-14, info = paste("a =", a0))
    expect_equal(drop(Dr %*% b), drop(ref_at(nd) %*% b), tolerance = 1e-12)
    expect_equal(unname(colSums(Dr, group = d$f)), unname(rowsum(ref_at(nd), d$f)), tolerance = 1e-12)
}
# one value per row, an integer variable given doubles, and a factor
a1 <- runif(n)
Dr <- design_replace(D, list("splines::ns(a, 3)" = eval(pv[[3L]], list(a = a1)), m = 1, g = factor("v", levels = c("u", "v"))))
nd <- transform(d, a = a1, m = 1L, g = factor("v", levels = c("u", "v")))
expect_equal(unname(as.matrix(Dr)), ref_at(nd), tolerance = 1e-14)
# the original design is unchanged, and the set-up and its cache are shared
expect_equal(unname(as.matrix(D)), unname(stats::model.matrix(fit)), tolerance = 0)
expect_identical(attr(Dr$setup, "xtx_shared"), attr(D$setup, "xtx_shared"))
expect_identical(dim(Dr), dim(D))
expect_identical(dimnames(Dr)[[2L]], dimnames(D)[[2L]])
# no values: the design itself
expect_identical(design_replace(D), D)
# errors: unknown variables, wrong shapes or levels, unnamed values
expect_error(design_replace(D, list(a = 1)), "Not a variable")
expect_error(design_replace(D, list("splines::ns(a, 3)" = c(1, 2))), "3 columns")
expect_error(design_replace(D, list("splines::ns(a, 3)" = matrix(0, 2, 3))), "rows or one")
expect_error(design_replace(D, list(f = factor("a", levels = c("a", "b")))), "levels")
expect_error(design_replace(D, list(z = "x")), "numeric")
expect_error(design_replace(D, list(1)), "named")
expect_error(design_replace(D, 1), "must be a list")
# a variable named like the argument of the function
dx <- data.frame(y = rnorm(20), x = runif(20))
Dx <- design_matrix(lm(y ~ x, dx), newdata = dx)
expect_equal(drop(design_replace(Dx, list(x = 0.5)) %*% c(1, 2)), rep(2, 20), tolerance = 0)
expect_error(design_replace(as.matrix(D), list(z = 1)), "design in memory")
