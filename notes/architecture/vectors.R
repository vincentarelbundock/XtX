# Set all thread budgets to 1 or 4 before launch, e.g.
# R_LIBS="$PWD/.arch/lib" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4 Rscript notes/architecture/vectors.R
library(XtX)
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
stopifnot(threads %in% c(1L, 4L), Sys.getenv("OPENBLAS_NUM_THREADS") == as.character(threads))
options(xtx.threads = threads)
message("R ", find.package("XtX"), " BLAS ", sessionInfo()$BLAS, " threads ", threads)

measure <- function(n, p) {
    # Identical signed data in both languages. Integer intermediates fit in 48 bits.
    v <- ((seq_len(n * p + p + n) + 33) * 65539) %% 16777213
    v <- ((v * v) %% 16777213) / 2^23 - 1
    M <- matrix(v[seq_len(n * p)], n)
    b <- v[n * p + seq_len(p)]
    u <- tail(v, n)
    X <- design_matrix(M)
    batch <- if (n == 100L) 32L else 1L
    reps <- 32L
    ops <- list(Xb = list(function() X %*% b, function() M %*% b),
                Xtu = list(function() crossprod(X, u), function() crossprod(M, u)))
    old <- options("matprod")
    on.exit(options(old))
    for (op in names(ops)) {
        times <- matrix(0, reps, 2L)
        results <- list()
        for (i in -1:reps) {
            for (j in if (i %% 2L) 2:1 else 1:2) {
                # Time the regular package route and a BLAS-only dense reference.
                options(matprod = if (j == 1L) "default" else "blas")
                f <- ops[[op]][[j]]
                start <- Sys.time()
                for (k in seq_len(batch)) z <- f()
                ms <- 1000 * as.numeric(difftime(Sys.time(), start, units = "secs")) / batch
                if (i > 0L) times[i, j] <- ms
                results[[j]] <- z
            }
        }
        a <- results[[1]]
        ref <- results[[2]]
        err <- max(abs(a - ref) / (1 + abs(ref)))
        stopifnot(identical(dim(a), dim(ref)), is.finite(err), err < 1e-9)
        med <- apply(times, 2, median)
        cat(paste("R", threads, n, p, op, reps, batch, med[1], med[2], med[1] / med[2], err,
                  sep = "\t"), "\n", sep = "")
    }
}

cat("lang\tthreads\tn\tp\tproduct\treps\tbatch\txtx_ms\tblas_ms\tratio\tmax_scaled_error\n")
measure(100L, 10L)
measure(200000L, 10L)
measure(20000L, 128L)
measure(4000L, 512L)
