# Run once per installed revision with Rscript bench/modelmatrix.R /path/to/library
lib <- commandArgs(trailingOnly = TRUE)
if (length(lib)) library(XtX, lib.loc = lib[[1L]]) else library(XtX)
options(xtx.threads = 1L)
set.seed(420)

measure <- function(label, run, iterations = 21L) {
    invisible(run())
    gc()
    res <- bench::mark(run(), iterations = iterations, check = FALSE, filter_gc = FALSE)
    cat(sprintf("%-40s %8.3f ms  %7.2f MiB allocated\n", label,
                1000 * as.numeric(res$median), as.numeric(res$mem_alloc) / 2^20))
}

# Build the design without allocating the dense matrix.
wide <- data.frame(x = rnorm(200), f = factor(1:200), g = factor(200:1))
measure("design_matrix, 80,000 columns", function() design_matrix(~ x * f * g, wide))
small <- transform(wide, f = gl(3, 1, 200))
measure("design_matrix, 6 columns", function() design_matrix(~ x * f, small), 201L)

# A small batch with the same factor levels still has all 80,000 columns.
batch <- wide[1:20, ]
measure("build and fill, 20 by 80,000", function() as.matrix(design_matrix(~ x * f * g, batch)))
