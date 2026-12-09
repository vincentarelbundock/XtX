# A purely numeric design: 118 numeric columns and an intercept, as many
# columns as the design with factors of the other benchmarks. The same
# timings: building the matrix from the data frame, then each operation on
# the prebuilt matrices (Xn dense, Dn the design matrix), whose building is
# not timed. Returns one row per operation and package: the median time in
# milliseconds and the memory allocated in MB.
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
# expressions themselves)
time <- function(operation, ..., check = close, iterations = 10) {
    res <- bench::mark(..., iterations = iters(iterations), check = check)
    data.frame(operation = operation,
               package = c("Base R, dense matrix", "xtx, design matrix"),
               ms = signif(as.numeric(res$median) * 1000, 3),
               MB = signif(as.numeric(res$mem_alloc) / 2^20, 3))
}
rbind(
    time("model.matrix()",       model.matrix(fn, num),        design_matrix(fn, num), check = FALSE),
    time("%*%",                  Xn %*% beta,                  Dn %*% beta),
    time("crossprod(D, w)",      crossprod(Xn, w),             crossprod(Dn, w)),
    time("crossprod(D)",         crossprod(Xn),                crossprod(Dn)),
    time('design_statistic(w * D, "sum", by = g)', rowsum(w * Xn, g),            design_statistic(w * Dn, "sum", by = g)),
    time("quadratic_diagonal()", base_diagonal(Xn, V),         quadratic_diagonal(Dn, V), iterations = 5))
