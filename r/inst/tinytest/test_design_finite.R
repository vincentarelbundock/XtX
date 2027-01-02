if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

# design_finite() agrees with the dense matrix: plain designs, row
# subsets, scaled designs and combinations, non-finite and huge values,
# dense-backed designs and plain matrices
set.seed(1)
n <- 200
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = rnorm(n),
    f = factor(sample(letters[1:3], n, TRUE)),
    g = factor(sample(1:4, n, TRUE)),
    b = sample(c(TRUE, FALSE), n, TRUE)
)
fits <- list(
    lm(y ~ f * x + poly(z, 2) + b, d),
    lm(y ~ f:g + x:z + log(abs(z)), d),
    glm(I(y > 0) ~ f * g * x, binomial, d),
    lm(y ~ splines::ns(x, 3) * f, d),
    lm(y ~ 0 + f + x, d)
)
truth <- function(X) all(is.finite(as.matrix(X)))
n_cases <- 0
chk <- function(X, label) {
    n_cases <<- n_cases + 1
    expect_identical(design_finite(X), truth(X), info = label)
}
for (k in seq_along(fits)) {
    m <- fits[[k]]
    X <- design_matrix(m)
    chk(X, paste(k, "plain"))
    chk(X[5:50, ], paste(k, "rows"))
    w <- runif(n)
    chk(w * X, paste(k, "scaled"))
    nd <- d
    nd$x <- nd$x + 1
    X2 <- design_matrix(m, newdata = nd)
    chk(w * X - w * X2, paste(k, "comb"))
    for (bad_val in c(NA, Inf, NaN, 1e200)) {
        nd <- d
        nd$x[3] <- bad_val
        X3 <- tryCatch(design_matrix(m, newdata = nd), error = function(e) NULL)
        if (!is.null(X3)) {
            chk(X3, paste(k, "x =", bad_val))
            chk(w * X - w * X3, paste(k, "comb x =", bad_val))
        }
    }
    chk(1e160 * X, paste(k, "huge scale"))
    s <- w
    s[7] <- Inf
    chk(s * X, paste(k, "inf scale"))
    chk(as_design(as.matrix(X)), paste(k, "dense-backed"))
    M <- as.matrix(X)
    M[2, 2] <- NA
    chk(as_design(M), paste(k, "dense NA"))
    chk(M, paste(k, "matrix NA"))
}

# the bound is cached in the design: a second check gives the same answer
X <- design_matrix(fits[[1]])
w <- runif(nrow(X))
expect_true(design_finite(w * X))
expect_true(design_finite(w * X))
expect_true(design_finite(X))

## Finiteness is entrywise. Adding two finite rows can overflow, while
## doubling either row genuinely produces a non-finite entry.
huge <- data.frame(x = c(1e308, 1e308))
for (D in list(design_matrix(~ 0 + x, huge), as_design(as.matrix(huge)))) {
    expect_true(design_finite(D))
    expect_true(design_finite(D - D))
    expect_false(design_finite(2 * D))
    expect_false(design_finite(D + D))
}
