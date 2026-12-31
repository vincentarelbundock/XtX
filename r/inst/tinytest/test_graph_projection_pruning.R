if (!at_home()) exit_file("at home only: not run on CRAN")
library(XtX)
set.seed(419)
n <- 16387L
dat <- data.frame(replicate(32L, rnorm(n)), x = rnorm(n), z = rnorm(n),
                  f = factor(seq_len(n) %% 7L), b = factor(seq_len(n) %% 2L))
dat$m <- I(cbind(A = rnorm(n), B = rnorm(n), C = rnorm(n)))
D <- design_matrix(~ . + x:f + z:b, dat)
X <- as.matrix(D)
ref <- crossprod(X)
w <- runif(n, -1, 1)
weighted <- crossprod(X, w * X)
short <- design_matrix(~ m + z * b, dat[1:17, ])
# Keep only the last part of m, then mix nonconsecutive parts with generated
# dummies, an intercept and a factor slope. No output needs the 32 extra terms.
idx <- function(x) match(x, colnames(D))
single <- cbind(idx("mC"), idx("mC"))
mixed <- cbind(idx(c("(Intercept)", "mC", "mA", "b1", "z:b1", "x:f6")),
               idx(c("mC", "mA", "mC", "mC", "x:f6", "mA")))
expect_false(anyNA(c(single, mixed)))
old <- options("xtx.threads", "xtx.structured")
for (workers in c(1L, 4L)) {
    options(xtx.threads = workers, xtx.structured = TRUE)
    for (ij in list(single, mixed)) {
        ji <- ij[, 2:1, drop = FALSE]
        expect_equal(design_fuse({
            g <- crossprod(D)
            list(g[ij], t(g)[ji])
        }), list(ref[ij], t(ref)[ji]))
    }
    expect_equal(design_fuse({crossprod(D, weights = w)}), weighted)
    expect_equal(design_fuse({crossprod(short)}), crossprod(as.matrix(short)))
}
options(old)
