if (!at_home()) exit_file("at home only: not run on CRAN")
# The core chooses the number of threads: a count (capped), 0 for all, a
# fraction rounded up; by default half of them, or fewer under a CPU quota.
library(XtX)
threads <- function(n, most) .Call(XtX:::C_xtx_threads, n, most)
expect_identical(
    vapply(c(0, 0.5, 0.01, 6, 99, 1), threads, 0L, most = 16L),
    c(16L, 8L, 1L, 6L, 16L, 1L)
)
expect_identical(threads(NA_real_, 1L), 1L)
expect_true(threads(NA_real_, 16L) %in% 1:8)

## A package that puts OpenMP on one thread for the whole process: the default follows, a number of the user does not.
if (!nzchar(Sys.getenv("OMP_THREAD_LIMIT")) && requireNamespace("mgcv", quietly = TRUE)) {
    code <- paste(
        "library(XtX); n <- XtX:::xtx_max_threads(); invisible(mgcv::gam(mpg ~ s(wt), data = mtcars)); a <- XtX:::design_threads();",
        "options(xtx.threads = 2); b <- XtX:::design_threads(); options(xtx.threads = 0); cat(a, b, XtX:::design_threads() == n, n)"
    )
    after_gam <- function(set) {
        system2(
            file.path(R.home("bin"), "Rscript"), c("-e", shQuote(code)), stdout = TRUE, stderr = FALSE,
            env = c(paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = ":"))), paste0("OMP_NUM_THREADS=", set))
        )
    }
    if (XtX:::xtx_max_threads() > 2L) {
        expect_match(after_gam(""), "^1 2 TRUE")
        expect_identical(after_gam("3"), "1 2 TRUE 3")
        expect_identical(after_gam("3,2"), "1 2 TRUE 3")
    }
}

if (!identical(Sys.info()[["sysname"]], "Linux") || !nzchar(Sys.which("systemd-run"))) {
    exit_file("control groups")
}
run <- function(quota, code) {
    suppressWarnings(system2(
        "systemd-run",
        c("--user", "--scope", "-q", "-p", paste0("CPUQuota=", quota, "%"), file.path(R.home("bin"), "Rscript"), "-e", shQuote(code)),
        stdout = TRUE, stderr = FALSE,
        env = paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = ":")))
    ))
}
m <- XtX:::xtx_max_threads()
if (nzchar(Sys.getenv("OMP_NUM_THREADS")) || XtX:::xtx_is_r_check() || m < 6L || !identical(run(100, "cat(1)"), "1")) {
    exit_file("no control group of this user, too few processors, or R CMD check (one thread by default)")
}
expect_identical(run(250, "cat(XtX:::design_threads())"), "2")
expect_identical(run(250, "options(xtx.threads = 4); cat(XtX:::design_threads())"), "4")
expect_identical(run(250, "options(xtx.threads = 0); cat(XtX:::design_threads())"), as.character(m))
