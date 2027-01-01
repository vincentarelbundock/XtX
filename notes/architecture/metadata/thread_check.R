## Run on a disposable archive instrumented with probe.py before make sync.
## ulimit -c 0
## R_LIBS="$build/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
##     Rscript --vanilla notes/architecture/metadata/thread_check.R
options(xtx.threads = 1L, xtx.dedup = FALSE, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
if (XtX:::xtx_max_threads() < 4L) stop("This check requires four available OpenMP workers.")

## Enough rows and columns for four independent chunks in each layout.
## Both interfaces use the same checked reducer. Small integer values give
## an exact reference no matter how the worker chunks are combined.
i <- seq_len(40000L)
d <- data.frame(x = as.double(i %% 31L - 15L), f = factor(i %% 32L))
key <- i %% 17L + 1L
D <- design_matrix(~ x * f, d)
A <- model.matrix(~ x * f, d)
g <- design_groups(D, key)
ref <- base::rowsum(A, key)

## Keep the selected input wide enough for four workers and repeat a column.
j <- c(ncol(A), seq_len(30L), ncol(A))
inputs <- list(design = D, selected = D[, j], dense = A)
check_team <- function(op, input, nt) {
    options(xtx.threads = nt, xtx.structured = TRUE)
    X <- inputs[[input]]
    expected <- if (input == "selected") ref[, j, drop = FALSE] else ref
    path <- tempfile("xtx-team-")
    Sys.setenv(XTX_PROBE_TEAMS = path)
    on.exit({
        Sys.unsetenv("XTX_PROBE_TEAMS")
        unlink(path)
    })
    actual <- if (op == "sum") design_statistic(X, "sum", by = g) else crossprod(g, X)
    stopifnot(identical(unname(actual), unname(expected)))
    if (!file.exists(path)) stop("No worker observations. Check the probe.py build and R_LIBS.")
    seen <- read.delim(path, header = FALSE, col.names = c("route", "size", "id"))
    ## Every logical chunk has rows, and every worker must receive one.
    route <- unique(seen$route)
    if (length(route) != 1L || !all(seen$size == nt) || !identical(sort(seen$id), seq_len(nt) - 1L)) {
        print(seen)
        stop("Expected ", nt, " active workers for ", input, ".")
    }
    cat(sprintf("%s\t%s\t%s\t%d\t%s\n", op, input, route, nt, paste(sort(seen$id), collapse = ",")))
    route
}

cat("operation\tinput\troute\tteam\tworker_ids\n")
for (input in names(inputs)) {
    for (nt in c(1L, 2L, 4L)) {
        actual <- check_team("sum", input, nt)
        stopifnot(identical(check_team("indicator", input, nt), actual))
    }
}
