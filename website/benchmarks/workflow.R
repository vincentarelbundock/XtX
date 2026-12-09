# One task, timed on several kinds of data and several sizes: least
# squares coefficients, cluster-robust standard errors, predictions on the
# data and predictions on new data. Base R and XtX run the same algebra,
# ols(); ols_Base() and ols_XtX() differ only in the matrices
# (model.matrix() or design_matrix()) and the function that sums rows by
# cluster (rowsum() or design_statistic()).
#
# The time includes building the matrices, from the formula and the data
# frames. Garbage collections are kept in the timings (filter_gc = FALSE):
# collecting the dense matrices is a cost of building them.
#
# Returns one row per data set, size and package: the median time in
# milliseconds and the memory allocated by R in MB.

# --- The task -----------------------------------------------------------------

# The algebra, shared: X and X_new are dense matrices or designs, and
# `gsum` sums the rows of a matrix by cluster.
ols <- function(X, X_new, y, cl, gsum) {
    XtXi <- chol2inv(chol(crossprod(X)))
    b <- drop(XtXi %*% crossprod(X, y))
    fitted <- drop(X %*% b)
    S <- gsum((y - fitted) * X, cl)              # scores summed by cluster
    V <- XtXi %*% crossprod(S) %*% XtXi          # cluster-robust variance (CR0)
    list(coef = b, se = sqrt(diag(V)), fitted = fitted,
         predicted = drop(X_new %*% b))
}

# The sums of the rows of a design by group, as rowsum() for a matrix
rowsum_XtX <- function(x, group) design_statistic(x, "sum", by = group)

# The two sides differ only in the matrices and the sums by cluster.
# f[-2] is the right-hand side of the formula, for the new data.
ols_Base <- function(f, d, d_new) {
    ols(model.matrix(f, d), model.matrix(f[-2], d_new), d$y, d$cl, rowsum)
}
ols_XtX <- function(f, d, d_new) {
    ols(design_matrix(f, d), design_matrix(f[-2], d_new), d$y, d$cl, rowsum_XtX)
}

# --- The data -----------------------------------------------------------------

# The four kinds of data (datasets.R, shared with the least squares
# comparison, bench/ols)
source("datasets.R", local = TRUE)
sizes <- if (quick) c(1e3, 1e4) else c(1e4, 1e5, 1e6)
size_iters <- function(n) iters(if (n >= 1e6) 3 else if (n >= 1e5) 10 else 20)

# --- Timings ------------------------------------------------------------------

run_case <- function(name, n) {
    spec <- datasets[[name]]
    f <- spec$f
    d <- spec$make(n);     d$y <- rnorm(n);  d$cl <- sample.int(1000, n, TRUE)
    d_new <- spec$make(n)
    k <- size_iters(n)
    mark <- function(...) {
        env <- parent.frame()
        bench::mark(..., iterations = k, check = close, filter_gc = FALSE, env = env)
    }
    from_data <- mark(
        ols_Base(f, d, d_new),
        ols_XtX(f, d, d_new))
    ms <- function(m) as.numeric(m$median) * 1000
    mb <- function(m) as.numeric(m$mem_alloc) / 2^20
    data.frame(dataset = name, p = ncol(model.matrix(f, d[1:2, ])), n = n,
               package = c("Base R", "XtX"),
               ms = signif(ms(from_data), 3), MB = signif(mb(from_data), 3))
}

do.call(rbind, lapply(names(datasets), function(name)
    do.call(rbind, lapply(sizes, function(n) run_case(name, n)))))
