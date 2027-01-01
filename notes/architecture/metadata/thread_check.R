## Run on a disposable archive instrumented with probe.py before make sync.
## ulimit -c 0
## R_LIBS="$build/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
##     Rscript --vanilla notes/architecture/metadata/thread_check.R
options(xtx.threads = 1L, xtx.dedup = FALSE, contrasts = c("contr.treatment", "contr.poly"))
suppressPackageStartupMessages(library(XtX))
if (XtX:::xtx_max_threads() < 4L) stop("This check requires four available OpenMP workers.")

## Enough rows and columns for four independent chunks on both routes.
## Small integer values make every group sum exact on either route.
i <- seq_len(40000L)
d <- data.frame(x = as.double(i %% 31L - 15L), f = factor(i %% 32L))
g <- i %% 17L + 1L
D <- design_matrix(~ x * f, d)
ref <- rowsum(model.matrix(~ x * f, d), g)

check_team <- function(route, nt) {
    options(xtx.threads = nt, xtx.structured = route == "structured")
    path <- tempfile("xtx-team-")
    Sys.setenv(XTX_PROBE_TEAMS = path)
    on.exit({
        Sys.unsetenv("XTX_PROBE_TEAMS")
        unlink(path)
    })
    actual <- design_statistic(D, "sum", by = g)
    stopifnot(identical(unname(actual), unname(ref)))
    if (!file.exists(path)) stop("No worker observations. Check the probe.py build and R_LIBS.")
    seen <- read.delim(path, header = FALSE, col.names = c("route", "size", "id"))
    ## Every logical chunk has rows, and every worker must receive one.
    if (!all(seen$route == route, seen$size == nt) || !identical(sort(seen$id), seq_len(nt) - 1L)) {
        print(seen)
        stop("Expected ", nt, " active workers on the ", route, " path.")
    }
    cat(sprintf("%s\t%d\t%s\n", route, nt, paste(sort(seen$id), collapse = ",")))
}

cat("route\tteam\tworker_ids\n")
for (route in c("structured", "row")) {
    for (nt in c(1L, 2L, 4L)) check_team(route, nt)
}
