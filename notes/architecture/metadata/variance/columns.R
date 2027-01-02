## Compare complete coded reductions on the same inputs with one and four workers.
suppressPackageStartupMessages(library(XtX))
n <- 1000000L
i <- seq_len(n)
X <- cbind(a = ((i * 73) %% 257 - 128) / 32, b = i %% 7, c = i %% 5)
reps <- as.integer(Sys.getenv("REPS", "5"))
clock <- microbenchmark::get_nanotime
nt <- as.integer(Sys.getenv("XTX_THREADS"))
options(xtx.threads = nt)
stopifnot(nt == XtX:::design_threads(), nt %in% c(1L, 4L), reps > 0)
cat("build\tthreads\tgroups\torder\tstat\tmedian_ms\n")
for (G in c(20L, 2000L, 100000L)) {
    id <- (i - 1L) %/% (n / G) + 1
    for (ordering in c("sorted", "shuffled")) {
        key <- if (ordering == "sorted") id else id[((i * 104729) %% n) + 1]
        g <- design_groups(design_matrix(X), key)
        for (stat in c("var", "sd")) {
            run <- function() design_statistic(X, stat, by = g)
            options(xtx.threads = 1L)
            ref <- run()
            options(xtx.threads = nt)
            stopifnot(identical(run(), ref))
            invisible(gc())
            times <- numeric(reps)
            for (j in seq_len(reps)) {
                start <- clock()
                out <- run()
                times[j] <- (clock() - start) / 1e6
                stopifnot(identical(out, ref))
            }
            cat(paste(Sys.getenv("XTX_BUILD"), nt, G, ordering, stat, median(times), sep = "\t"), "\n", sep = "")
        }
    }
}
