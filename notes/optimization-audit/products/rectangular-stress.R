# Run once per library and compare the serialized results with cmp.
library(XtX)
set.seed(2034)
x <- matrix(rnorm(16 * 64), 16L, 64L)
z <- c(0, 1, -0., NA_real_, NaN, -Inf, Inf, 1e-200, 1e200, 1e-300, 1e300)
x[sample(length(x), 200)] <- sample(z, 200, replace = TRUE)
y <- x[, 64:1]
X <- XtX:::as_jac(design_matrix(~ 0 + ., as.data.frame(x), na.action = na.pass))
Y <- XtX:::as_jac(design_matrix(~ 0 + ., as.data.frame(y), na.action = na.pass))
XtX:::xtx_min_chunk_rows(1L)
draw <- function(i) {
    n <- sample(0:30, 1L)
    a <- if (runif(1) > .25) sample(64L, sample(0:81, 1), replace = TRUE)
    b <- if (runif(1) > .25) sample(64L, sample(0:81, 1), replace = TRUE)
    rows <- sample(16L, n, TRUE)
    w <- if (runif(1) > .25) sample(z, n, TRUE)
    grp <- if (runif(1) > .25) sample(0:3, n, TRUE)
    .Call(XtX:::C_xtx_jac_gram_sel, X, if (runif(1) < .5) Y, a, b, w, rows, grp, 3L, 1L)
}
saveRDS(lapply(1:250, draw), commandArgs(trailingOnly = TRUE)[1])
