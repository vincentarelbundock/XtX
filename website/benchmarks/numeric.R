# A purely numeric design: 118 numeric columns and an intercept, as many
# columns as the design with factors of the other benchmarks. The same
# timings: building the matrix from the data frame, then each operation on
# the prebuilt matrices (Xn dense, Dn the design matrix), whose building is
# not timed. Returns one row per operation and package: the median time in
# milliseconds (for xtx, the first call on a fresh design, first_call() in
# setup.R, except for building the matrix), the repeated median time of xtx
# and the memory allocated in MB.
p <- 118
num <- as.data.frame(matrix(rnorm(n * p), n, p))
names(num) <- paste0("x", seq_len(p))
fn <- reformulate(names(num), "y")
num$y <- rnorm(n)
Xn <- model.matrix(fn, num)
Dn <- design_matrix(fn, num)

beta <- rnorm(ncol(Xn))
w <- rnorm(n)
g <- sample(1:20, n, TRUE)
V <- crossprod(matrix(rnorm(ncol(Xn)^2), ncol(Xn))) / ncol(Xn)
base_diagonal <- function(X, V) rowSums((X %*% V) * X)

# base R, then xtx (passed on as `...`, so that bench::mark() times the
# expressions themselves); `first`, the xtx operation as a function of the
# design, for its first call on a fresh design
make <- function() design_matrix(fn, num)
time <- function(operation, ..., first = NULL, check = close, iterations = 10) {
    res <- bench::mark(..., iterations = iters(iterations), check = check)
    ms <- as.numeric(res$median) * 1000
    repeated <- NA
    if (!is.null(first)) {
        xtx <- first_call(first, make, iterations) * 1000
        ms[2] <- xtx[["first"]]
        repeated <- xtx[["repeated"]]
    }
    data.frame(operation = operation,
               package = c("Base R, dense matrix", "xtx, design matrix"),
               ms = signif(ms, 3),
               repeated_ms = signif(c(NA, repeated), 3),
               MB = signif(as.numeric(res$mem_alloc) / 2^20, 3))
}
grouped <- 'design_statistic(w * D, "sum", by = g)'
rbind(
    time("model.matrix()",       model.matrix(fn, num), design_matrix(fn, num), check = FALSE),
    time("%*%",                  Xn %*% beta,           Dn %*% beta,
         first = function(D) D %*% beta),
    time("crossprod(D, w)",      crossprod(Xn, w),      crossprod(Dn, w),
         first = function(D) crossprod(D, w)),
    time("crossprod(D)",         crossprod(Xn),         crossprod(Dn),
         first = function(D) crossprod(D)),
    time(grouped,                rowsum(w * Xn, g),     design_statistic(w * Dn, "sum", by = g),
         first = function(D) design_statistic(w * D, "sum", by = g)),
    time("quadratic_diagonal()", base_diagonal(Xn, V),  quadratic_diagonal(Dn, V), iterations = 5,
         first = function(D) quadratic_diagonal(D, V)))
