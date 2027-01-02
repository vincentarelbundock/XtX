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
    layout <- Sys.getenv("XTX_PROBE_LAYOUT")
    if (!nzchar(layout)) {
        layout <- tempfile("xtx-layout-")
        Sys.setenv(XTX_PROBE_LAYOUT = layout)
        on.exit({
            Sys.unsetenv("XTX_PROBE_LAYOUT")
            unlink(layout)
        })
    }
    Sys.setenv(XTX_PROBE_TEAMS = path)
    on.exit({
        Sys.unsetenv("XTX_PROBE_TEAMS")
        unlink(path)
    }, add = TRUE)
    actual <- if (op == "sum") design_statistic(X, "sum", by = g) else crossprod(g, X)
    stopifnot(identical(unname(actual), unname(expected)))
    if (!file.exists(path)) stop("No worker observations. Check the probe.py build and R_LIBS.")
    seen <- read.delim(path, header = FALSE, col.names = c("route", "size", "id"))
    ## Every worker must actually receive a nonempty row or column chunk.
    route <- unique(seen$route)
    if (length(route) != 1L || !all(seen$size == nt) || !identical(sort(seen$id), seq_len(nt) - 1L)) {
        print(seen)
        stop("Expected ", nt, " active workers for ", input, ".")
    }
    fields <- strsplit(tail(readLines(layout), 1L), " ", fixed = TRUE)[[1L]]
    counts <- setNames(as.numeric(sub(".*=", "", fields)), sub("=.*", "", fields))
    ## The key is independent of f. Expect exactly one range check per
    ## row and no replays, whichever schedule the reducer chooses.
    stopifnot(counts[["status"]] == 1, counts[["workers"]] == nt, counts[["checked"]] == nrow(X))
    if (route == "column") {
        stopifnot(counts[["column_workers"]] == nt, counts[["column_dots"]] == g$G,
                  counts[["column_values"]] == nrow(X) * ncol(X), counts[["rows"]] == 0,
                  counts[["peak"]] >= nt * g$G * counts[["dot_bytes"]])
    } else {
        stopifnot(counts[["rows"]] == nrow(X))
    }
    cat(sprintf("%s\t%s\t%s\t%d\t%s\t%d\t%d\n", op, input, route, nt,
                paste(sort(seen$id), collapse = ","), counts[["dots"]], counts[["checked"]]))
    route
}

cat("operation\tinput\troute\tteam\tworker_ids\tdots_per_worker\tcodes_checked\n")
for (input in names(inputs)) {
    for (nt in c(1L, 2L, 4L)) {
        actual <- check_team("sum", input, nt)
        stopifnot(identical(check_team("indicator", input, nt), actual))
    }
}
