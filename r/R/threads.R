#' Number of threads used by XtX
#'
#' Resolves the option `xtx.threads` (see the section Options of
#' [XtX-package]) into a number of threads, or sets that option after
#' checking the value. Users set the option directly with
#' `options(xtx.threads = )`; this function is exported for the package
#' 'xtx.fit', whose own kernels need the resolved number.
#'
#' @param n Number of threads: an integer, `0` for all available threads,
#'   or a number strictly between 0 and 1 for that fraction of them (rounded
#'   up). More threads than available are capped, with a warning. `NULL`
#'   returns the current setting.
#' @return The number of threads (invisibly when setting).
#' @examples
#' design_threads()
#' old <- options(xtx.threads = 2)
#' design_threads()
#' options(old)
#' @noRd
design_threads <- function(n = NULL) {
    if (is.null(n)) {
        n <- getOption("xtx.threads")
        if (is.null(n)) {
            n <- if (xtx_is_r_check()) 1L else 0.5
        }
        return(xtx_resolve_threads(n, warn = FALSE))
    }
    n <- xtx_resolve_threads(n, warn = TRUE)
    options(xtx.threads = n)
    invisible(n)
}

## Is this process a worker forked by 'parallel' (as those of mclapply())?
## Such a process has the namespace of 'parallel' loaded.
xtx_in_fork <- function() {
    isNamespaceLoaded("parallel") &&
        tryCatch(isTRUE(get("isChild", envir = asNamespace("parallel"))()), error = function(e) FALSE)
}

## The available threads: OpenMP's maximum, capped by OMP_THREAD_LIMIT; one
## in a process forked from the one that loaded the package, where OpenMP's
## threads do not exist (see r/src/init.c).
xtx_max_threads <- function() {
    lim <- suppressWarnings(as.integer(Sys.getenv("OMP_THREAD_LIMIT")))
    if (is.na(lim) || lim < 1L) {
        lim <- .Machine$integer.max
    }
    max(1L, min(.Call(C_xtx_omp_max_threads), lim))
}

## For the tests: the fewest rows of a chunk of a threaded reduction (8192;
## also half of it per chunk of R's fill), set to `n` (unless NULL) so that
## the threaded paths run on small data. Returns the previous value
## (invisibly when setting). Restore it with xtx_min_chunk_rows(8192).
xtx_min_chunk_rows <- function(n = NULL) {
    old <- .Call(C_xtx_min_chunk_rows, if (is.null(n)) NULL else as.numeric(n))
    if (is.null(n)) old else invisible(old)
}

## n (a count >= 0, 0 for all, or a fraction in (0, 1)) as a number of
## threads in 1 .. xtx_max_threads(), as fixest's check_set_nthreads().
xtx_resolve_threads <- function(n, warn) {
    ok <- is.numeric(n) && length(n) == 1L && !is.na(n) && ((n > 0 && n < 1) || (n >= 0 && n == round(n)))
    if (!ok) {
        stop(
            "`n` must be a number of threads (0 for all of them) or a fraction strictly between 0 and 1.",
            call. = FALSE
        )
    }
    m <- xtx_max_threads()
    if (n == 0) {
        return(m)
    }
    if (n < 1) {
        return(max(1L, as.integer(ceiling(m * n))))
    }
    if (n > m) {
        if (warn) {
            warning(
                sprintf(
                    "Asked for %d threads while the maximum is %d. Set to %d threads instead.",
                    as.integer(n),
                    m,
                    m
                ),
                call. = FALSE
            )
        }
        return(m)
    }
    as.integer(n)
}

## Under R CMD check, detected as fixest does (many _R_CHECK* variables).
## Resolved once per session: R CMD check sets these variables before R
## starts, and reading the whole environment costs more than many of the
## products that ask for the number of threads.
xtx_is_r_check <- function() {
    if (is.null(xtx_session$r_check)) {
        xtx_session$r_check <- sum(grepl("_R_CHECK", names(Sys.getenv()), fixed = TRUE)) > 10
    }
    xtx_session$r_check
}

xtx_session <- new.env(parent = emptyenv())
