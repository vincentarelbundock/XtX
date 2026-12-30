# Three tiers of tests (see inst/tinytest/helpers.R):
#  * CRAN, the default here: inst/tinytest/test_cran.R only (every exported
#    function once, in memory), on one thread and in this process. The
#    `pattern` below selects it. Every other file also starts with
#    `if (!at_home()) exit_file(...)`, for a user who calls
#    tinytest::test_package("XtX"), which is not at home.
#  * default tier, at home: every feature in memory and on a DuckDB table.
#    Set R_NOT_CRAN=true (or NOT_CRAN=true).
#  * full tier: XTX_TESTS=full (Parquet, every parity loop, the slow
#    regression tests).
#
# At home, the test files run in parallel worker processes: XTX_TEST_NCPU
# of them if set, one (in this process, as tinytest does by default) when
# _R_CHECK_LIMIT_CORES_ is set, else min(4, cores - 1). Each worker
# gets an equal share of the threads (option xtx.threads), so the
# workers do not oversubscribe the cores; files that set threads themselves
# (design_threads()) restore the worker's value.
if (requireNamespace("tinytest", quietly = TRUE)) {
    is_true <- function(v) identical(tolower(Sys.getenv(v)), "true")
    home <- is_true("R_NOT_CRAN") || is_true("NOT_CRAN") || nzchar(Sys.getenv("XTX_TESTS"))
    if (!home) {
        options(xtx.threads = 1L)
        tinytest::test_package("XtX", at_home = FALSE, pattern = "^test_cran[.]R$")
    } else {
        ncpu <- suppressWarnings(as.integer(Sys.getenv("XTX_TEST_NCPU")))
        cores <- parallel::detectCores()
        if (is.na(cores)) {
            cores <- 1L
        }
        if (is.na(ncpu)) {
            limit <- Sys.getenv("_R_CHECK_LIMIT_CORES_")
            ncpu <- if (nzchar(limit) && !identical(toupper(limit), "FALSE")) 1L else min(4L, cores - 1L)
        }
        if (ncpu > 1L) {
            cl <- parallel::makeCluster(ncpu, outfile = "")
            parallel::clusterCall(cl, function(n) options(xtx.threads = n), max(1L, cores %/% ncpu))
            tryCatch(tinytest::test_package("XtX", at_home = TRUE, ncpu = cl), finally = parallel::stopCluster(cl))
        } else {
            tinytest::test_package("XtX", at_home = TRUE)
        }
    }
}
