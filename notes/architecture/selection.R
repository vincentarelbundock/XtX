# One process per build and budget. Set OMP_NUM_THREADS and BLAS threads
# before launch. Compilation and binding are one-time costs repeated in the TSV.
library(XtX)
threads <- as.integer(Sys.getenv("OMP_NUM_THREADS"))
reps <- as.integer(Sys.getenv("REPS", "16"))
stopifnot(threads %in% c(1L, 4L), reps > 0L)
options(xtx.threads = threads)
message("R ", find.package("XtX"), " threads ", threads, " BLAS ", sessionInfo()$BLAS)

logistic <- function(X, b, y) {
    eta <- as.vector(X %*% b)
    negative <- eta < 0
    base <- (1 - negative) - y
    t <- exp(-abs(eta))
    inv <- 1 / (1 + t)
    tail <- t * inv
    v <- log1p(t) + base * eta
    u <- base - (1 - 2 * negative) * tail
    w <- tail * inv
    list(value = sum(v), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
}

# Same deterministic binary fractions and column-major order in both hosts.
n <- 20000L
p <- 128L
v <- ((seq_len(n * p + n + (reps + 2L) * p) + 33) * 65539) %% 16777213
v <- ((v * v) %% 16777213) / 2^23 - 1
M <- matrix(v[seq_len(n * p)], n)
X <- design_matrix(M)
y <- as.double(v[n * p + seq_len(n)] > 0)
B <- matrix(tail(v, (reps + 2L) * p) / 8, p)
clock <- function() 1000 * as.numeric(Sys.time())
start <- clock()
bind <- design_compile(logistic, fixed = "y")
ready <- clock()
step <- bind(X, fixed = list(y = y))
bound <- clock()
select <- list(value = "value", gradient = "gradient", hessian = "hessian", all = NULL)
cat("build\tlang\tthreads\tround\toutputs\tcompile_ms\tbind_ms\tcall_ms\tchecksum\tmax_scaled_error\n")
for (i in -1:reps) {
    b <- B[, i + 2L]
    results <- times <- list()
    for (key in if (i %% 2L) rev(names(select)) else names(select)) {
        wanted <- select[[key]]
        start_call <- clock()
        z <- step(b = b, outputs = wanted)
        times[[key]] <- clock() - start_call
        results[[key]] <- z
    }
    if (i == -1L) {
        first <- results
        saved <- serialize(first, NULL)
    }
    ref <- logistic(M, b, y)
    for (key in names(results)) {
        z <- results[[key]]
        stopifnot(identical(names(z), if (key == "all") names(ref) else key))
        err <- max(vapply(names(z), function(k) {
            x <- z[[k]]
            r <- if (k == "gradient") as.vector(ref[[k]]) else ref[[k]]
            stopifnot(identical(dim(x), dim(r)), length(x) == length(r))
            max(abs(x - r) / (1 + abs(r)))
        }, numeric(1)))
        stopifnot(is.finite(err), err < 1e-9)
        if (i > 0L) cat(paste(Sys.getenv("BUILD", "local"), "R", threads, i, key,
                              ready - start, bound - ready, times[[key]], sum(unlist(z)^2),
                              err, sep = "\t"), "\n", sep = "")
    }
}
stopifnot(identical(first, unserialize(saved)))
