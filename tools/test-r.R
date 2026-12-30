# Run the installed package's tinytest files at home, in parallel worker
# processes with load balancing: Rscript tools/test-r.R [ncpu]
#
# tinytest::test_package(ncpu = ) hands each worker a fixed block of files
# (parLapply), so the slow files (the four shards of the differential tests,
# the remote files) can land on one worker. Here the workers take the next
# file when they are free, slowest first. Set XTX_TESTS=full for the full tier.
# Exit status 1 when a test fails.
invisible(loadNamespace("tinytest"))  # (its as.data.frame() method)
args <- commandArgs(trailingOnly = TRUE)
cores <- parallel::detectCores()
if (is.na(cores)) cores <- 1L
ncpu <- if (length(args)) as.integer(args[1]) else max(1L, cores %/% 2L)
dir <- system.file("tinytest", package = "XtX")
if (!nzchar(dir)) stop("XtX is not installed")
files <- list.files(dir, "^test.*[.]R$", full.names = TRUE)
slow <- grepl("routes|differential|test_remote[.]R|methods|hostile|golden", basename(files))
files <- c(files[slow], files[!slow])

# A file that changes the number of threads of the process (some packages set
# OpenMP's for all) would take the threaded tests away from the next files of
# this worker, without a failure: `lost` says so, and is a failure below.
run <- function(f) {
    suppressPackageStartupMessages(library(XtX))
    ## (the default number follows OpenMP's limit; a file may leave the option changed)
    threads <- function() {
        old <- options(xtx.threads = NULL)
        on.exit(options(old))
        XtX:::design_threads()
    }
    old <- options(xtx.threads = getOption("xtx.threads"))
    on.exit(options(old))
    before <- threads()
    results <- as.data.frame(tinytest::run_test_file(f, at_home = TRUE, verbose = 0))
    after <- threads()
    lost <- if (after != before) sprintf("%s changed the default number of threads from %d to %d", basename(f), before, after)
    list(results = results, lost = lost)
}
t0 <- Sys.time()
if (ncpu > 1L) {
    cl <- parallel::makeCluster(ncpu)
    on.exit(parallel::stopCluster(cl))
    # an equal share of the threads each, so the workers do not oversubscribe
    parallel::clusterCall(cl, function(n) options(xtx.threads = n), max(1L, cores %/% ncpu))
    res <- parallel::parLapplyLB(cl, files, run, chunk.size = 1L)
} else {
    res <- lapply(files, run)
}
d <- do.call(rbind, lapply(res, `[[`, "results"))
lost <- unlist(lapply(res, `[[`, "lost"))
fails <- d[!d$result, , drop = FALSE]
cat(sprintf("%d results, %d failures, %d files, %d workers, %.0f s\n", nrow(d), nrow(fails),
            length(files), ncpu, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
if (nrow(fails)) {
    print(fails[, intersect(c("file", "first", "call", "diff"), names(fails))])
}
writeLines(as.character(lost))
if (nrow(fails) || length(lost)) {
    quit(status = 1L)
}
