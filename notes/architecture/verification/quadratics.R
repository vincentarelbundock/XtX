## R worker for quadratics.py. The manifest uses one-based positions.
options(xtx.threads = as.integer(Sys.getenv("XTX_THREADS")), matprod = "default")
suppressPackageStartupMessages(library(XtX))
root <- commandArgs(trailingOnly = TRUE)[1L]
read_data <- function(name) {
    path <- file.path(root, name)
    readBin(path, "double", n = file.size(path) / 8, endian = "little")
}
x <- read_data("x")
f <- rep_len(1:3, length(x))
encoding <- rbind(c(1, 0), c(0, 1), c(-1, -1))
M <- unname(cbind(1, x, 1, encoding[f, ]))
blocks <- design_blocks(list(
    list(names = "one"), list(names = "x", values = list(x)),
    list(names = "z", values = list(rep(1, length(x)))),
    list(names = c("a", "b"), codes = f, encoding = encoding)
), n = length(x))
designs <- list(raw = M, dense = design_matrix(M), structured = blocks)
for (line in readLines(file.path(root, "manifest"))) {
    fields <- strsplit(line, " ", fixed = TRUE)[[1L]]
    key <- fields[1L]
    cols <- as.integer(fields[-1L])
    V <- matrix(read_data(key), nrow = length(cols), byrow = TRUE)
    for (layout in names(designs)) {
        A <- designs[[layout]]
        if (!identical(cols, 1:5)) A <- A[, cols]
        value <- quadratic_diagonal(A, V)
        stopifnot(is.null(dim(value)))
        cat(paste(layout, key, sep = "."), length(value),
            paste(sprintf("%a", value), collapse = " "), sep = "\t")
        cat("\n")
    }
}
