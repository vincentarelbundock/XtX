# Measure a checkout from its root, or pass an installed package library
# as the sole argument to compare revisions in separate R processes:
# OPENBLAS_NUM_THREADS=1 Rscript --vanilla bench/performance_candidates.R /path/to/library
# Set XTX_BENCH_THREADS to change the number of xtx workers.
lib <- commandArgs(trailingOnly = TRUE)
if (length(lib)) library(XtX, lib.loc = lib[[1L]]) else pkgload::load_all(".", export_all = FALSE)
options(xtx.threads = as.integer(Sys.getenv("XTX_BENCH_THREADS", "1")))
set.seed(420)
cat(R.version.string, "\nBLAS:", unname(extSoftVersion()["BLAS"]),
    "\nxtx threads:", getOption("xtx.threads"), "\n")

measure <- function(label, run) {
    invisible(run())
    gc()
    res <- bench::mark(run(), iterations = 7L, check = FALSE, filter_gc = FALSE, memory = FALSE)
    cat(sprintf("%-42s %9.3f ms\n", label, 1000 * as.numeric(res$median)))
}

n <- 100000L
D <- design_matrix(~ x, data.frame(x = rnorm(n)))
g <- sample(c(1L, 20000001L), n, TRUE)
measure("colSums, two widely spaced integer IDs", function() design_statistic(D, "sum", by = g))

d <- data.frame(x = rnorm(50000), f = factor(sample.int(200L, 50000, TRUE)))
D <- design_matrix(~ x + f, d)
j <- c(2L, 100L)
measure("D[, j], 2 of 201 columns", function() D[, j])

n <- 500000L
lv <- data.frame(id = seq_len(5000L) + 0.25)
ids <- sample(c(lv$id, 5001.25), n, replace = TRUE)
D <- design_matrix(~ x, data.frame(x = as.double(seq_len(n))))
measure("design_groups, 500k double IDs vs levels", function() design_groups(D, list(id = ids), lv))

n <- 100000L
d <- data.frame(x = rnorm(n), f = factor(sample.int(1000L, n, TRUE)))
D <- design_matrix(~ x + f, d)
p <- ncol(D)
V <- crossprod(matrix(rnorm(p * p) / sqrt(p), p))
measure("diag_xvxt, 1,000 factor levels", function() design_products(D, V = V, outputs = "diag_xvxt"))
measure("qr, full rank, 100k by 1,001", function() qr(D))

n <- 20000L
p <- 40L
d <- as.data.frame(matrix(rnorm(n * p), n, p))
A <- design_matrix(~ . - 1, d)
d[[1L]] <- rnorm(n)
B <- design_matrix(~ . - 1, d)
measure("crossprod, two numeric 20k by 40 designs", function() crossprod(A, B))

n <- 100000L
for (levels in c(20L, 1000L, 2000L)) {
    d <- data.frame(x = rnorm(n), f = factor(sample.int(levels, n, TRUE)))
    D <- design_matrix(~ x + f, d)
    beta <- rnorm(ncol(D))
    measure(sprintf("prediction, %d factor levels", levels), function() D %*% beta)
}

D <- design_matrix(~ x, data.frame(x = rnorm(1000000L)))
rows <- sample.int(nrow(D), 100L)
measure("subset, 100 of 1 million rows", function() D[rows, ])

X <- matrix(rnorm(n * 40L), ncol = 40L)
D <- runif(n) * design_matrix(X)
beta <- rnorm(ncol(D))
measure("prediction, scaled dense 100k by 40", function() D %*% beta)
