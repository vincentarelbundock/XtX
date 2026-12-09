# Column means on prebuilt matrices (setup.R): base R on the dense matrix,
# xtx on the design, so that neither time includes building the matrix. Both
# models of the base R chart: the model with factors (X, DX: mostly dummies,
# whose zeros xtx skips) and 118 numeric variables with an intercept, built
# as in numeric.R (no zeros to skip). Returns one row per model and package:
# the median time in milliseconds (for xtx, the first call on a fresh design,
# first_call() in setup.R), the repeated median time of xtx and the memory
# allocated in MB.
p <- 118
num <- as.data.frame(matrix(rnorm(n * p), n, p))
fn <- reformulate(names(num))
Xn <- model.matrix(fn, num)
Dn <- design_matrix(fn, num)

time <- function(model, X, D, make) {
    res <- bench::mark(colMeans(X), colMeans(D), iterations = iters(20), check = close)
    ms <- as.numeric(res$median) * 1000
    xtx <- first_call(colMeans, make, iterations = 20) * 1000
    data.frame(model = model, operation = "colMeans(D)",
               package = c("Base R, dense matrix", "xtx, design matrix"),
               ms = signif(c(ms[1], xtx[["first"]]), 3),
               repeated_ms = signif(c(NA, xtx[["repeated"]]), 3),
               MB = signif(as.numeric(res$mem_alloc) / 2^20, 3))
}
rbind(time("Numeric and factors", X, DX, function() design_matrix(fo, big)),
      time("Numeric only", Xn, Dn, function() design_matrix(fn, num)))
