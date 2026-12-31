# See weighted.sh. A pilot above CAP_MS is reported once and labelled cold.
library(XtX)
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
options(xtx.threads = threads)
message("R ", find.package("XtX"), " threads ", threads, " BLAS ", sessionInfo()$BLAS)
reps <- as.integer(Sys.getenv("REPS"))
cap <- as.numeric(Sys.getenv("CAP_MS"))
products <- function(X, b, w) {
    z <- as.vector(X %*% b)
    list(value = sum(z), hessian = crossprod(X, X * w))
}

for (p in as.integer(commandArgs(TRUE))) {
    n <- switch(as.character(p), "10" = 200000L, "128" = 20000L, "512" = 4000L, stop("Invalid width"))
    set.seed(33)
    M <- matrix(rnorm(n * p), n)
    X <- design_matrix(M)
    b <- numeric(p)
    smooth <- 0.5 + 0.25 * sin(2 * pi * seq_len(n) / n)
    for (kind in c("positive", "signed")) {
        w <- if (kind == "positive") smooth else smooth * rep_len(c(-1, 1), n)
        calls <- list(ordinary = function() crossprod(X, X * w),
                      legacy = function() crossprod(X, weights = w),
                      blas = function() crossprod(M, M * w))
        if (Sys.getenv("PREPARED") == "1") {
            step <- XtX:::xtx_prepare_rows(products, X, fixed = list(w = w))
            calls$prepared <- function() step(b = b, outputs = "hessian")$hessian
        }
        ref <- crossprod(M, M * w)
        raw <- results <- list()
        for (i in 0:reps) {
            order <- if (i %% 2L) rev(names(calls)) else names(calls)
            for (key in order) {
                if (i && raw[[key]][1] > cap) next
                f <- calls[[key]]
                start <- Sys.time()
                value <- f()
                ms <- 1000 * as.numeric(difftime(Sys.time(), start, units = "secs"))
                raw[[key]] <- c(raw[[key]], ms)
                results[[key]] <- value
            }
        }
        for (key in names(calls)) {
            z <- results[[key]]
            err <- max(abs(z - ref) / (1 + abs(ref)))
            stopifnot(identical(dim(z), dim(ref)), is.finite(err), err < 1e-8)
            times <- raw[[key]]
            cold <- length(times) == 1L
            if (!cold) times <- times[-1L]
            cat(paste(Sys.getenv("REVISION"), "R", threads, n, p, kind, key,
                      if (cold) "cold" else "warm", median(times), max(abs(z - t(z))), err,
                      paste(times, collapse = ","), sep = "\t"), "\n", sep = "")
        }
    }
}
