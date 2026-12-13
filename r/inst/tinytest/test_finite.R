if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

ref <- function(x) unname(rowSums(!is.finite(as.matrix(x))) == 0)

# fuzzed data with Inf, -Inf, 1e300, NA and NaN, and NA factor codes
set.seed(202)
formulas <- list(
    y ~ x1 * f1 + f2,
    y ~ x1 * x2 + o1, # 1e300 * 1e300 overflows
    y ~ poly(z, 2) * f1 + ch + lg,
    y ~ x1:f2 + m,
    y ~ 0 + f1:x2
)
for (k in 1:40) {
    n <- sample(6:40, 1)
    d <- fuzz_data(n, special = TRUE, na = k %% 2 == 0)
    fo <- formulas[[1 + k %% length(formulas)]]
    D <- design_matrix(fo, d) # NA rows dropped, as by model.matrix()
    expect_identical(XtX:::finite_rows(D), ref(D), info = paste(deparse(fo), "k =", k))
    D <- design_matrix(D, d) # every row (na.pass)
    s <- rnorm(n)
    if (n >= 3) {
        s[sample(n, 1)] <- sample(c(Inf, NaN, 1e300), 1)
    }
    D1 <- design_matrix(D, transform(d, x2 = x2 * 2))
    for (J in list(s * D, D1 - D, s * D1 + 2 * D)) {
        expect_identical(XtX:::finite_rows(J), ref(J), info = paste(deparse(fo), "k =", k, "(combination)"))
    }
}

# a product of finite variables that overflows, and Inf times a zero
d <- data.frame(a = c(1, 1e200, 2), b = c(1, 1e200, 3), f = factor(c("u", "v", "u")))
expect_identical(XtX:::finite_rows(design_matrix(~ a:b, d)), c(TRUE, FALSE, TRUE))
d2 <- data.frame(x = c(1, Inf, 2), f = factor(c("u", "u", "v")))
expect_identical(XtX:::finite_rows(design_matrix(~ x:f, d2)), ref(design_matrix(~ x:f, d2)))

# threads do not change the answer
d <- fuzz_data(5000, special = TRUE, na = TRUE)
D <- design_matrix(y ~ x1 * f1 + x2 * f2, d)
old <- design_threads()
design_threads(4)
expect_identical(XtX:::finite_rows(D), ref(D))
design_threads(old)

expect_error(XtX:::finite_rows(matrix(1)), "xtx_matrix")

# the core's row kernel with a non-finite coefficient: zero entries meet it
# (0 * Inf is NaN) as in the dense product
d3 <- data.frame(x = c(1, Inf, 2, 3), f = factor(c("u", "v", "u", "v")))
D3 <- design_matrix(~ x * f, d3)
M3 <- as.matrix(D3)
for (b in list(c(1, 2, Inf, 4), c(1, NA, 3, 4), c(1, 2, 3, 4))) {
    J3 <- XtX:::as_jac(D3)
    o <- .Call(
        XtX:::C_xtx_jac_mult,
        XtX:::jac_args(J3)[[1]],
        XtX:::jac_args(J3)[[2]],
        XtX:::jac_args(J3)[[3]],
        NULL,
        NULL,
        NULL,
        matrix(b, ncol = 1),
        NULL,
        1L
    )
    expect_equal(drop(o), drop(unname(M3) %*% b))
}
