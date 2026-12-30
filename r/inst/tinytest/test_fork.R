# A forked process inherits the state of GCC's OpenMP runtime without its
# threads: the kernels must run on one thread there, or they hang.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
if (.Platform$OS.type == "windows") {
    exit_file("no fork() on Windows")
}
library(XtX)
nmax <- .Call(XtX:::C_xtx_omp_max_threads)
if (nmax < 2L) {
    exit_file("one thread only")
}

old_opts <- options(xtx.threads = 2)
old_rows <- XtX:::xtx_min_chunk_rows(64)
set.seed(1)
n <- 6500
d <- data.frame(x = rnorm(n), f = factor(sample(letters, n, TRUE)), g = sample(1:9, n, TRUE))
D <- design_matrix(~ x * f, d)
run <- function() {
    list(
        as.matrix(design_matrix(~ x * f, d)),
        crossprod(D),
        crossprod(D, d$x),
        colSums(D),
        XtX:::quadratic_diagonal(D, diag(ncol(D))),
        design_statistic(D, "mean", by = d$g)
    )
}

# the value of a function in a forked process, or "hung" after 30 seconds
in_fork <- function(f) {
    job <- parallel::mcparallel(f())
    out <- parallel::mccollect(job, wait = FALSE, timeout = 30)
    if (is.null(out)) {
        tools::pskill(job$pid, tools::SIGKILL)
        out <- list(list(threads = "hung"))
    }
    suppressWarnings(parallel::mccollect(job))
    out[[1L]]
}

# the parent runs on several threads before and after the fork
expect_equal(XtX:::design_threads(), 2L)
parent <- run()
child <- in_fork(function() list(threads = XtX:::design_threads(), values = run()))
expect_equal(child$threads, 1L)
expect_equal(child$values, parent)
expect_equal(XtX:::design_threads(), 2L)
expect_identical(run(), parent)

# a BLAS with OpenMP threads, which the parent has used, runs on one there too
Z <- matrix(rnorm(4e5), 2000)
invisible(Z %*% t(Z[1:200, ]))
N <- design_matrix(Z)
expect_equal(in_fork(function() crossprod(N)), crossprod(N))
expect_equal(in_fork(function() crossprod(N, weights = Z[, 1]^2)), crossprod(N, weights = Z[, 1]^2))
expect_equal(in_fork(function() qr(N)$rank), 200L)

# a worker that loads the package itself
expect_false(XtX:::xtx_in_fork())
expect_true(in_fork(XtX:::xtx_in_fork))

XtX:::xtx_min_chunk_rows(old_rows)
options(old_opts)
