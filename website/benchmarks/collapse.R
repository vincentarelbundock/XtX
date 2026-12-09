# Column and grouped statistics against collapse, on prebuilt matrices:
# collapse on the dense matrix, xtx on the design, so that neither time
# includes building the matrix. Two models with 119 columns: the model with
# factors of setup.R (X, DX: mostly dummies, whose zeros xtx skips) and 118
# numeric variables with an intercept (no zeros to skip). Both packages run
# on one thread. collapse runs with na.rm = FALSE: designs have no missing
# values to skip, and its default (na.rm = TRUE) checks every value, which
# makes its weighted sums about three times slower. Returns one row per
# model, operation and package: the median time in milliseconds (for xtx,
# the first call on a fresh design, first_call() in setup.R), the repeated
# median time of xtx and the memory allocated in MB.
library(collapse)
set_collapse(nthreads = 1)
w <- runif(n)
g <- big$cl  # 1,000 groups

p <- 118
num <- as.data.frame(matrix(rnorm(n * p), n, p))
fn <- reformulate(names(num))
Xn <- model.matrix(fn, num)
Dn <- design_matrix(fn, num)

time <- function(model, X, D, make) {
    firsts <- list(
        "colMeans(D)" = function(D) colMeans(D),
        "colSums(w * D)" = function(D) colSums(w * D),
        'design_statistic(D, "mean", by = g)' = function(D) design_statistic(D, "mean", by = g),
        'design_statistic(w * D, "sum", by = g)' = function(D) design_statistic(w * D, "sum", by = g))
    ops <- list(
        "colMeans(D)" = bench::mark(fmean(X, na.rm = FALSE), colMeans(D),
                                    iterations = iters(20), check = close),
        "colSums(w * D)" = bench::mark(fsum(X, w = w, na.rm = FALSE), colSums(w * D),
                                       iterations = iters(20), check = close),
        'design_statistic(D, "mean", by = g)' = bench::mark(
            fmean(X, g, na.rm = FALSE), design_statistic(D, "mean", by = g),
            iterations = iters(20), check = close),
        'design_statistic(w * D, "sum", by = g)' = bench::mark(
            fsum(X, g, w, na.rm = FALSE), design_statistic(w * D, "sum", by = g),
            iterations = iters(20), check = close))
    do.call(rbind, lapply(names(ops), function(op) {
        res <- ops[[op]]
        ms <- as.numeric(res$median) * 1000
        xtx <- first_call(firsts[[op]], make, iterations = 20) * 1000
        data.frame(model = model, operation = op,
                   package = c("collapse, dense matrix", "xtx, design matrix"),
                   ms = signif(c(ms[1], xtx[["first"]]), 3),
                   repeated_ms = signif(c(NA, xtx[["repeated"]]), 3),
                   MB = signif(as.numeric(res$mem_alloc) / 2^20, 3))
    }))
}
rbind(time("Numeric and factors", X, DX, function() design_matrix(fo, big)),
      time("Numeric only", Xn, Dn, function() design_matrix(fn, num)))
