# An OpenBLAS with threads of its own, or Apple's Accelerate since macOS 15,
# runs on one thread while the threads of XtX split the rows, and is given
# back its threads after.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
library(XtX)
quadratic_diagonal <- XtX:::quadratic_diagonal
state <- function() .Call(XtX:::C_xtx_blas_state)
if (grepl("openblas-pthread", extSoftVersion()[["BLAS"]], fixed = TRUE)) {
    expect_false(is.null(state()))
}
if (grepl("vecLib", extSoftVersion()[["BLAS"]], fixed = TRUE) &&
    numeric_version(Sys.info()[["release"]], strict = FALSE) >= "24") {  # (Darwin 24: macOS 15)
    expect_false(is.null(state()))
}
if (is.null(state())) {
    exit_file("the BLAS has no threads of its own")
}
threads <- state()[1L]
if (threads < 2L || XtX:::xtx_max_threads() < 2L) {
    exit_file("one thread only")
}

old <- options(xtx.threads = 2, xtx.dedup = FALSE)
set.seed(1)
n <- 40000
d <- as.data.frame(matrix(rnorm(n * 20), n))
# (with interactions: crossprod(D, Y) and D %*% B do not use the BLAS for
# plain columns)
D <- design_matrix(reformulate(c(names(d), paste0("V1:", names(d)[-1]))), d)
p <- ncol(D)
V <- crossprod(matrix(rnorm(p * p), p))
B <- matrix(rnorm(p * 5), p)
Y <- matrix(rnorm(n * 5), n)
w <- runif(n)
operations <- list(
    quadratic_diagonal = function() XtX:::quadratic_diagonal(D, V),
    crossprod = function() crossprod(D),
    weighted = function() crossprod(D, weights = w),
    transpose = function() crossprod(D, Y),
    product = function() D %*% B,
    products = function() design_fuse({list(crossprod(D, w * D), crossprod(D, w * Y))}),
    qr = function() qr(design_matrix(~., d))$qr
)
invisible(state())
for (name in names(operations)) {
    operations[[name]]()
    after <- state()
    expect_true(after[2L] > 0L, info = name)
    expect_equal(after[1L], threads, info = name)
}

# with one thread of XtX, only quadratic_diagonal() limits the BLAS, and its
# result is that of several threads bit for bit
several <- operations$quadratic_diagonal()
invisible(state())
options(xtx.threads = 1)
expect_identical(operations$quadratic_diagonal(), several)
expect_true(state()[2L] > 0L)
operations$crossprod()
expect_equal(state(), c(threads, 0L))
options(old)
