# Multithreaded reductions (crossprod(), colSums() and colMeans() with or
# without groups): the rows are split into fixed blocks, one per thread,
# whose sums are added in a fixed order. Results are identical for a given
# number of threads; with one thread they are those of the single-threaded
# kernels; with different numbers of threads they agree up to rounding.
if (!at_home()) {
    exit_file("at home only: not run on CRAN")
}
source("helpers.R")
library(XtX)

old_threads <- design_threads()
old_opts <- options(xtx.dedup = FALSE)

set.seed(42)
n <- 40000
d <- data.frame(
    y = rnorm(n),
    x = rnorm(n),
    z = runif(n),
    f1 = factor(sample(sprintf("a%02d", 1:12), n, TRUE)),
    f2 = factor(sample(letters[1:5], n, TRUE)),
    g = sample(1:40, n, TRUE)
)
w <- runif(n)
wna <- w
wna[c(7, 20000, 39999)] <- NA
Y <- cbind(d$y, d$z)
Yna <- Y
Yna[c(11, 30001), 2] <- NA

# every reduction, on the structured and the row kernels
reductions <- function(d, w, wna, Y, Yna) {
    out <- list()
    for (st in c(TRUE, FALSE)) {
        options(xtx.structured = st)
        for (fo in list(~ x * f1 + f2, ~ f1 * f2, ~ x + z + x:z, ~ z:f1:f2 + x)) {
            D <- design_matrix(fo, d)
            k <- paste(if (st) "structured" else "row", deparse(fo))
            out[[paste(k, "X'X")]] <- crossprod(D)
            out[[paste(k, "X'WX")]] <- crossprod(w * D)
            out[[paste(k, "X'WX NA")]] <- crossprod(wna * D)
            out[[paste(k, "X'Y")]] <- crossprod(D, Y)
            out[[paste(k, "X'Y NA")]] <- crossprod(D, Yna)
            out[[paste(k, "X'Z")]] <- crossprod(D, design_matrix(~ f2 * z, d))
            out[[paste(k, "J'J")]] <- crossprod(w * D - D)
            out[[paste(k, "colSums")]] <- colSums(D)
            out[[paste(k, "colMeans")]] <- colMeans(w * D)
            out[[paste(k, "colSums group")]] <- design_statistic(D, "sum", by = d$g)
            out[[paste(k, "colMeans group")]] <- design_statistic(w * D, "mean", by = d$g)
            out[[paste(k, "%*%")]] <- D %*% seq_len(ncol(D))
        }
    }
    options(xtx.structured = TRUE)
    out
}

# one thread: the values of the single-threaded kernels before threading,
# stored as hexadecimal strings by sprintf("%a"). Local runs only, not on
# CI (the CI variable, which GitHub Actions sets): the dense parts use BLAS,
# whose sums depend on the library and on the processor it selects its
# kernels for (OpenBLAS's Nehalem kernels change 10 of the entries, as on
# the Ubuntu runners). The file holds
# r1 (without %*%) as computed by the package before multithreaded
# reductions (main at 369557e), with this file's code up to `r1 <- ...`:
# lapply(r1, function(v) sprintf("%a", as.vector(v))). The structured X'Y,
# colSums and colMeans entries were recomputed when X'Y began to sum the
# intercept and single numeric variables in place (four chains per block):
# they moved by at most 1e-14 relative. (The stored values need these 40000
# rows; the threaded checks below run on fewer rows, with smaller chunks.)
design_threads(1)
ref_file <- "threads_ref.rds"
if (at_home() && !nzchar(Sys.getenv("CI")) && file.exists(ref_file)) {
    r1 <- reductions(d, w, wna, Y, Yna)
    ref <- readRDS(ref_file)
    for (k in names(ref)) {
        v <- r1[[k]]
        expect_true(identical(sprintf("%a", as.vector(v)), ref[[k]]), info = paste("1 thread, stored:", k))
    }
}

# the threaded checks on 6500 rows: chunks of at least 64 rows
# (XtX:::xtx_min_chunk_rows(), 8192 by default); the structured kernels
# split the rows in blocks of 2048 rows, so 4 blocks for up to 4 threads
small <- 1:6500
args <- list(d[small, ], w[small], wna[small], Y[small, ], Yna[small, ])
args[[3]][c(7, 4000, 6499)] <- NA
args[[5]][c(11, 5001), 2] <- NA
old_chunk <- XtX:::xtx_min_chunk_rows(64)
r1 <- do.call(reductions, args)
r1b <- do.call(reductions, args)
for (k in names(r1)) {
    expect_true(strict_identical(r1[[k]], r1b[[k]]), info = paste("1 thread, repeated:", k))
}

# several threads (when OpenMP is available)
if (.Call(XtX:::C_xtx_omp_max_threads) > 1L) {
    nmax <- min(4L, .Call(XtX:::C_xtx_omp_max_threads))
    for (nt in unique(c(2L, nmax))) {
        design_threads(nt)
        ra <- do.call(reductions, args)
        rb <- do.call(reductions, args)
        for (k in names(r1)) {
            expect_true(strict_identical(ra[[k]], rb[[k]]), info = paste(nt, "threads, repeated:", k))
            expect_equal(ra[[k]], r1[[k]], tolerance = 1e-10, info = paste(nt, "threads vs 1:", k))
        }
        # the threaded path ran: some sums differ in the last digits
        expect_true(!all(mapply(strict_identical, ra, r1)), info = paste(nt, "threads: threaded"))
        for (st in c("structured", "row")) {
            expect_true(
                !all(mapply(strict_identical, ra[grepl(st, names(ra))], r1[grepl(st, names(r1))])),
                info = paste(nt, "threads: threaded,", st)
            )
        }
    }
    # small problems run on one thread (the default chunks)
    XtX:::xtx_min_chunk_rows(old_chunk)
    design_threads(nmax)
    ds <- d[1:2000, ]
    Ds <- design_matrix(~ x * f1 + f2, ds)
    s4 <- list(crossprod(Ds), design_statistic(Ds, "sum", by = ds$g), crossprod(Ds, ds$y))
    design_threads(1)
    s1 <- list(crossprod(Ds), design_statistic(Ds, "sum", by = ds$g), crossprod(Ds, ds$y))
    expect_true(strict_identical(s4, s1))
}
XtX:::xtx_min_chunk_rows(old_chunk)

design_threads(old_threads)
options(old_opts)
