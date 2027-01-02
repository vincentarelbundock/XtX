## Use the R library instrumented with probe.py, once per XTX_THREADS setting.
## ulimit -c 0
## XTX_THREADS=4 R_LIBS="$build/lib" Rscript --vanilla notes/architecture/metadata/group_validation.R
threads <- as.integer(Sys.getenv("XTX_THREADS", "1"))
stopifnot(threads %in% c(1L, 4L))
Sys.setenv(OPENBLAS_NUM_THREADS = 1L, OMP_NUM_THREADS = threads, OMP_DYNAMIC = "FALSE")
options(xtx.threads = threads)
suppressPackageStartupMessages(library(XtX))

i <- seq_len(40000L)
X <- matrix(seq_len(length(i) * 8L) %% 23L - 11, nrow = length(i))
key <- i %% 17L + 1L
scores <- function(X, u, w) {
    list(first = crossprod(X, u), second = crossprod(X, w), combined = crossprod(X, u + w))
}
step <- design_prepare(scores, X, coefficients = NULL, rows = c("u", "w"), by = design_groups(X, key))
## Small integers keep every reference product and partial sum exact.
reference <- function(v) unname(base::rowsum(X * v, key))

local({
    path <- Sys.getenv("XTX_PROBE_LAYOUT")
    if (!nzchar(path)) {
        path <- tempfile("xtx-layout-")
        Sys.setenv(XTX_PROBE_LAYOUT = path)
        on.exit({
            Sys.unsetenv("XTX_PROBE_LAYOUT")
            unlink(path)
        })
    }
    seen <- if (file.exists(path)) length(readLines(path)) else 0L
    cat("threads\tbatch\toutputs\tn\tG\tworkers\tcolumn_values\trows\tchecked\n")
    for (batch in 1:2) {
        u <- (3 * i + batch) %% 19 - 9
        w <- (7 * i - batch) %% 31 - 15
        want <- list(first = reference(u), second = reference(w), combined = reference(u + w))
        previous <- NULL
        for (k in seq_along(want)) {
            outputs <- names(want)[seq_len(k)]
            got <- step(u = u, w = w, outputs = outputs)
            stopifnot(identical(as.integer(got$keys), 1:17), identical(got[outputs], want[outputs]))
            if (k > 1L) stopifnot(identical(got[names(previous)], previous))
            previous <- got

            if (!file.exists(path)) stop("No layout records. Check the probe.py build and R_LIBS.")
            log <- readLines(path)
            stopifnot(length(log) == seen + 1L)
            seen <- length(log)
            fields <- strsplit(log[seen], " ", fixed = TRUE)[[1L]]
            counts <- setNames(as.numeric(sub(".*=", "", fields)), sub("=.*", "", fields))
            stopifnot(counts[["status"]] == 1, counts[["n"]] == nrow(X), counts[["G"]] == 17)
            if (!"column_values" %in% names(counts)) counts["column_values"] <- 0
            cat(sprintf("%d\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%d\n", threads, batch,
                        paste(outputs, collapse = ","), counts[["n"]], counts[["G"]], counts[["workers"]],
                        counts[["column_values"]], counts[["rows"]], counts[["checked"]]))
        }
    }
})
