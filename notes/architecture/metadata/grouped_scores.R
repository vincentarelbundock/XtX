## Set XTX_THREADS and BLAS limits before launching R. One installed build per process.
threads <- as.integer(Sys.getenv("XTX_THREADS"))
stopifnot(threads %in% c(1L, 4L))
options(xtx.threads = threads)
suppressPackageStartupMessages(library(XtX))
stopifnot(XtX:::design_threads() == threads)
expected <- Sys.getenv("XTX_EXPECT")
if (nzchar(expected)) stopifnot(startsWith(find.package("XtX"), expected))
now <- microbenchmark::get_nanotime

set.seed(11)
n <- 1000000L
A <- matrix(rnorm(n * 3L), n)
X <- design_matrix(A)
inputs <- list(raw = A, design = X)
run <- function(x, g) design_statistic(x, "sum", by = g)

for (G in c(100000L, 64L)) {
    key <- sample(rep_len(seq_len(G), n))
    g <- design_groups(X, key)
    ref <- base::rowsum(A, key)
    for (x in inputs) {
        got <- run(x, g)
        stopifnot(identical(dim(got), dim(ref)), max(abs(got - ref)) < 1e-10)
    }
    got <- NULL
    invisible(gc())

    ## Alternate the two inputs. Each sample is milliseconds per call.
    ms <- matrix(0, 7L, 2L)
    for (i in seq_len(7L)) {
        indices <- if (i %% 2L == 1L) 1:2 else 2:1
        for (j in indices) {
            x <- inputs[[j]]
            start <- now()
            for (k in 1:3) run(x, g)
            ms[i, j] <- (now() - start) / 3e6
        }
    }
    for (j in seq_along(inputs)) {
        cat(sprintf("%d %d %s %.6f\n", threads, G, names(inputs)[j], median(ms[, j])))
    }
}
