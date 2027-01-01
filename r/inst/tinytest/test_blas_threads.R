# An OpenBLAS with threads of its own, or Apple's Accelerate since macOS 15,
# runs on one thread while the threads of XtX split the rows, and is given
# back its threads after.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)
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
fo <- reformulate(c(names(d), paste0("V1:", names(d)[-1])))
D <- design_matrix(fo, d)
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
    products = function() list(crossprod(D, w * D), crossprod(D, w * Y)),
    qr = function() qr(design_matrix(~., d))$qr
)
invisible(state())
for (name in names(operations)) {
    operations[[name]]()
    after <- state()
    expect_true(after[2L] > 0L, info = name)
    expect_equal(after[1L], threads, info = name)
}

# A mixed factor design can evaluate rows without using the BLAS.
# Its caller must still see the original thread setting.
mixed <- data.frame(x = d$V1, f = gl(3L, 1L, n))
F <- design_matrix(~ x * f, mixed)
q <- quadratic_diagonal(F, diag(ncol(F)))
expect_equal(state()[1L], threads)
expect_equal(q, unname(rowSums(model.matrix(~ x * f, mixed)^2)))

# Check the BLAS limit and restoration directly. Compute the reference
# afterwards so it cannot alter the observed state.
several <- operations$quadratic_diagonal()
invisible(state())
options(xtx.threads = 1)
one <- operations$quadratic_diagonal()
expect_true(state()[2L] > 0L)
operations$crossprod()
expect_equal(state(), c(threads, 0L))
ref <- quad_reference(model.matrix(fo, d), V)
expect_true(within_roundoff(one, ref))
expect_true(within_roundoff(several, ref))
options(old)
